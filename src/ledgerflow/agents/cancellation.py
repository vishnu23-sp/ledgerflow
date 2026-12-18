"""An optional cooperative cancellation gate for an interactive agent turn."""

from threading import Lock


class TurnCancellation:
    def __init__(self):
        self._lock = Lock()
        self._cancelled = False
        self._finishing = False

    def cancel(self) -> bool:
        with self._lock:
            if self._finishing or self._cancelled:
                return False
            self._cancelled = True
            return True

    @property
    def cancelled(self) -> bool:
        with self._lock:
            return self._cancelled

    def finish(self) -> bool:
        """Reserve completion before persisting the report scope."""
        with self._lock:
            if self._cancelled:
                return False
            self._finishing = True
            return True
