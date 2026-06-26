from __future__ import annotations

import queue
import threading
from dataclasses import dataclass
from typing import Any

from .db import Database
from .ltx_runner import LtxRunner


@dataclass(frozen=True)
class JobItem:
    job_id: int
    kind: str
    request: dict[str, Any]


class JobQueue:
    def __init__(self, db: Database, runner: LtxRunner):
        self.db = db
        self.runner = runner
        self._queue: queue.Queue[JobItem] = queue.Queue()
        self._thread = threading.Thread(target=self._work, daemon=True)
        self._thread.start()

    def enqueue(self, kind: str, title: str, request: dict[str, Any]) -> int:
        job_id = self.db.create_job(kind, title, request)
        self._queue.put(JobItem(job_id=job_id, kind=kind, request=request))
        return job_id

    def _work(self) -> None:
        while True:
            item = self._queue.get()
            try:
                if item.kind == "inference":
                    self.runner.run_inference(item.job_id, item.request)
                elif item.kind == "training":
                    self.runner.run_training(item.job_id, item.request)
                else:
                    self.db.update_job(item.job_id, status="failed", log=f"Unknown job kind: {item.kind}")
            except Exception as exc:
                self.db.update_job(item.job_id, status="failed", log=str(exc))
            finally:
                self._queue.task_done()
