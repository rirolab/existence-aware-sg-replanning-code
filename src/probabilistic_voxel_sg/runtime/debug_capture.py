"""Frame-boundary debug mode control; never changes inference or beliefs."""
from threading import Lock

DEBUG_CAPTURE_TOPIC = "/pvsg/debug_image_control"
MAJOR_OBJECT_EVENTS = frozenset({"object_added", "object_activated", "object_deletion_candidate"})


class DebugCaptureControl:
    def __init__(self, session_id: str, enabled: bool = False):
        self.session_id = session_id
        self._lock = Lock()
        self._requested = {"enabled": bool(enabled), "request_id": None}

    def request(self, payload):
        if not isinstance(payload, dict) or set(payload) != {"mapping_session_id", "enabled", "request_id"}:
            raise ValueError("invalid debug capture request")
        if payload["mapping_session_id"] != self.session_id:
            raise ValueError("debug capture request belongs to another mapping session")
        if type(payload["enabled"]) is not bool or not isinstance(payload["request_id"], str) or not 0 < len(payload["request_id"]) <= 64:
            raise ValueError("invalid debug capture mode/request ID")
        with self._lock:
            self._requested = {"enabled": payload["enabled"], "request_id": payload["request_id"]}

    def begin_frame(self):
        with self._lock:
            return dict(self._requested)
