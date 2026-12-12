"""In-process operational metrics (counters + simple histograms). Thread-safe.
Replaceable by a Prometheus registry later without touching call sites."""

from __future__ import annotations

import threading
from collections import defaultdict


def _key(name: str, labels: dict[str, str] | None) -> str:
    if not labels:
        return name
    return name + "{" + ",".join(f"{k}={labels[k]}" for k in sorted(labels)) + "}"


class Metrics:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._counters: dict[str, float] = defaultdict(float)
        self._hist: dict[str, dict[str, float]] = {}

    def inc(self, name: str, labels: dict[str, str] | None = None, value: float = 1.0) -> None:
        with self._lock:
            self._counters[_key(name, labels)] += value

    def observe(self, name: str, value: float, labels: dict[str, str] | None = None) -> None:
        k = _key(name, labels)
        with self._lock:
            h = self._hist.get(k)
            if h is None:
                self._hist[k] = {"count": 1, "sum": value, "min": value, "max": value}
            else:
                h["count"] += 1
                h["sum"] += value
                h["min"] = min(h["min"], value)
                h["max"] = max(h["max"], value)

    def snapshot(self) -> dict:
        with self._lock:
            return {
                "counters": dict(self._counters),
                "histograms": {k: {kk: round(vv, 4) for kk, vv in v.items()} for k, v in self._hist.items()},
            }


METRICS = Metrics()
