"""Background job execution. `JobRunner` is the seam: today a single in-process worker thread
(one GPU is used serially anyway); later a real queue can implement the same interface."""

from __future__ import annotations

import queue
import threading
from collections.abc import Callable
from typing import Protocol

from arabic_ocr.core.logging import get_logger

log = get_logger(__name__)

JobFn = Callable[[threading.Event], None]


class JobRunner(Protocol):
    def submit(self, job_id: str, fn: JobFn) -> None: ...
    def cancel(self, job_id: str) -> bool: ...
    def alive(self) -> bool: ...
    def shutdown(self, timeout: float = 5.0) -> None: ...


class ThreadJobRunner:
    """FIFO queue + one worker thread. Cancellation is cooperative (checked between pages)."""

    def __init__(self) -> None:
        self._q: queue.Queue[tuple[str, JobFn] | None] = queue.Queue()
        self._cancel: dict[str, threading.Event] = {}
        self._lock = threading.Lock()
        self._thread = threading.Thread(target=self._loop, name="job-worker", daemon=True)
        self._thread.start()

    def submit(self, job_id: str, fn: JobFn) -> None:
        with self._lock:
            self._cancel[job_id] = threading.Event()
        self._q.put((job_id, fn))

    def cancel(self, job_id: str) -> bool:
        with self._lock:
            ev = self._cancel.get(job_id)
        if ev is None:
            return False
        ev.set()
        return True

    def alive(self) -> bool:
        return self._thread.is_alive()

    def shutdown(self, timeout: float = 5.0) -> None:
        with self._lock:
            for ev in self._cancel.values():
                ev.set()
        self._q.put(None)
        self._thread.join(timeout)

    def _loop(self) -> None:
        while True:
            item = self._q.get()
            if item is None:
                return
            job_id, fn = item
            with self._lock:
                ev = self._cancel.get(job_id, threading.Event())
            try:
                fn(ev)
            except Exception:  # the job function records its own failure; this is a last resort
                log.exception("job crashed", extra={"job_id": job_id})
            finally:
                with self._lock:
                    self._cancel.pop(job_id, None)


class InlineJobRunner:
    """Runs the job synchronously inside submit(). For tests and scripts."""

    def __init__(self) -> None:
        self._cancel: dict[str, threading.Event] = {}

    def submit(self, job_id: str, fn: JobFn) -> None:
        ev = threading.Event()
        self._cancel[job_id] = ev
        try:
            fn(ev)
        finally:
            self._cancel.pop(job_id, None)

    def cancel(self, job_id: str) -> bool:
        ev = self._cancel.get(job_id)
        if ev:
            ev.set()
        return ev is not None

    def alive(self) -> bool:
        return True

    def shutdown(self, timeout: float = 5.0) -> None:
        return None
