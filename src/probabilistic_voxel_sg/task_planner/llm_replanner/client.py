"""K parallel calls to an OpenAI-compatible chat endpoint (vLLM)."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import itertools
import json
import os
import threading
from time import perf_counter, sleep
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen


# Requests in flight from this process (all episodes together): too many at once overflow the SSH tunnel.
_INFLIGHT = threading.BoundedSemaphore(int(os.environ.get("LLM_REPLANNER_MAX_INFLIGHT", "384")))
_RETRIES = 4  # connection errors are retried; they are not answers of the model


class ChatClient:
    """url may list several replicas of the same model (comma-separated); requests rotate over them.

    max_tokens bounds every answer: a compact plan answer is 150–350 tokens, and samples that loop until
    the bound would otherwise set the wall time of the whole batch (they count as format errors).
    """

    def __init__(self, url, model, *, thinking=False, timeout_s=600., max_tokens=None):
        self.urls = [u.strip() for u in str(url).split(",") if u.strip()]
        self.url, self.model, self.thinking, self.timeout_s = self.urls[0], model, bool(thinking), float(timeout_s)
        self.max_tokens = max_tokens or (16384 if thinking else 640)
        self._next, self._lock = itertools.count(), threading.Lock()

    def _url(self):
        with self._lock:
            return self.urls[next(self._next) % len(self.urls)]

    def one(self, system, user, schema, name, temperature, seed, max_tokens=None):
        """One call -> {"temperature", "seed", "content", "reasoning", "data", "error", "seconds"}."""
        body = {
            "model": self.model, "temperature": temperature, "seed": seed, "max_tokens": max_tokens or self.max_tokens,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
            "chat_template_kwargs": {"enable_thinking": self.thinking},
            "response_format": {"type": "json_schema", "json_schema": {"name": name, "strict": True, "schema": schema}},
        }
        row = {"temperature": temperature, "seed": seed, "content": None, "reasoning": None, "data": None, "error": None,
               "attempts": 0}
        started = perf_counter()
        with _INFLIGHT:
            for attempt in range(_RETRIES):
                row["attempts"] = attempt + 1
                try:
                    request = Request(self._url(), data=json.dumps(body).encode(),
                                      headers={"Content-Type": "application/json"}, method="POST")
                    with urlopen(request, timeout=self.timeout_s) as response:
                        result = json.loads(response.read().decode())
                except HTTPError as error:
                    row["error"] = "HTTP %s: %s" % (error.code, error.read().decode(errors="replace")[:300])
                    if error.code < 500:
                        break
                except (URLError, OSError) as error:  # connection reset/refused, timeout
                    row["error"] = "%s: %s" % (type(error).__name__, str(error)[:300])
                else:
                    row["error"] = None
                    break
                sleep(2 ** attempt)
            if row["error"] is None:
                try:
                    choice = result["choices"][0]
                    message = choice["message"]
                    row["content"] = message.get("content")
                    row["reasoning"] = message.get("reasoning_content") or message.get("reasoning")
                    row["usage"] = result.get("usage")
                    if choice.get("finish_reason") == "length":
                        raise ValueError("answer cut at max_tokens")
                    row["data"] = json.loads(row["content"])
                except (ValueError, KeyError, IndexError, TypeError) as error:
                    row["error"] = "%s: %s" % (type(error).__name__, str(error)[:300])
        row["seconds"] = round(perf_counter() - started, 2)
        return row

    def many(self, jobs):
        """jobs: list of (system, user, schema, name, temperature, seed[, max_tokens]) -> rows in the same order."""
        with ThreadPoolExecutor(max_workers=max(1, len(jobs))) as pool:
            return list(pool.map(lambda job: self.one(*job), jobs))
