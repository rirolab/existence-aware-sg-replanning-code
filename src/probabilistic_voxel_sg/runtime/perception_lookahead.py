"""One inference in flight, with backpressure and no output frame queue."""
from concurrent.futures import ThreadPoolExecutor


class PerceptionLookahead:
    """Only the owner mutates mapping state; the task only decodes/infers RGB.

    Start after current-frame appearance RPCs. Do not start a second task until
    the first is consumed. Input selection happens inside the task, so it takes
    the newest sensor pair available at that time, including after input gaps.
    """

    def __init__(self):
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="pvsg-perception")
        self._pending = None

    @property
    def pending(self):
        return self._pending is not None

    def start(self, task, *args):
        if self.pending:
            raise RuntimeError("perception lookahead already in flight")
        self._pending = self._executor.submit(task, *args)

    def take(self):
        future, self._pending = self._pending, None
        if future is None:
            raise RuntimeError("no perception lookahead in flight")
        return future.result()

    def close(self):
        # The owner sets its stop Event first; queue waits and RPCs are bounded.
        self._executor.shutdown(wait=True, cancel_futures=True)
