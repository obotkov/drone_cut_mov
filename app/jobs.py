"""Простая очередь задач в процессе: анализ (несколько потоков) и экспорт (1 поток на GPU).

Для одного пользователя и одной машины этого достаточно; если понадобится —
заменяется на Redis + RQ/Celery без изменения API.
"""
from __future__ import annotations

import threading
import time
import traceback
import uuid
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field, asdict
from typing import Callable


@dataclass
class Job:
    id: str
    kind: str
    title: str
    status: str = "queued"   # queued | running | done | error
    progress: float = 0.0
    created: float = field(default_factory=time.time)
    started: float | None = None
    finished: float | None = None
    result: object = None
    error: str | None = None
    log: list[str] = field(default_factory=list)


class JobQueue:
    def __init__(self, analysis_workers: int = 3, export_workers: int = 1):
        self._jobs: dict[str, Job] = {}
        self._lock = threading.Lock()
        self._pools = {
            "analyze": ThreadPoolExecutor(analysis_workers, thread_name_prefix="analyze"),
            "export": ThreadPoolExecutor(export_workers, thread_name_prefix="export"),
        }

    def submit(self, kind: str, title: str, fn: Callable[[Job], object]) -> Job:
        job = Job(id=uuid.uuid4().hex[:10], kind=kind, title=title)
        with self._lock:
            self._jobs[job.id] = job

        def run():
            job.status, job.started = "running", time.time()
            try:
                job.result = fn(job)
                job.status, job.progress = "done", 1.0
            except Exception as e:  # noqa: BLE001
                job.status, job.error = "error", f"{e}"
                job.log.append(traceback.format_exc()[-2000:])
            finally:
                job.finished = time.time()

        self._pools[kind].submit(run)
        return job

    def get(self, job_id: str) -> Job | None:
        return self._jobs.get(job_id)

    def list(self, limit: int = 100) -> list[dict]:
        with self._lock:
            jobs = sorted(self._jobs.values(), key=lambda j: j.created, reverse=True)[:limit]
        out = []
        for j in jobs:
            d = asdict(j)
            d["log"] = j.log[-5:]
            if j.kind == "analyze":
                d["result"] = None  # большие данные отдаём через /api/clip
            out.append(d)
        return out

    def active_paths(self) -> set[str]:
        return {j.title for j in self._jobs.values() if j.kind == "analyze" and j.status in ("queued", "running")}
