import logging
from concurrent.futures import ThreadPoolExecutor
from threading import BoundedSemaphore, Event, Lock
from uuid import uuid4

logger = logging.getLogger(__name__)


class JobCancelled(Exception):
    pass


class QueueFull(Exception):
    pass


class JobQueue:
    def __init__(self, workers, size):
        self.pool = ThreadPoolExecutor(max_workers=workers, thread_name_prefix="visionquery")
        self.slots = BoundedSemaphore(workers + size)
        self.lock = Lock()
        self.jobs = {}

    def submit(self, kind, function, *, on_cancel=None):
        if not self.slots.acquire(blocking=False):
            raise QueueFull
        job_id = uuid4().hex
        signal = Event()
        row = dict(id=job_id, kind=kind, status="queued", progress=0.0, message="Queued", result=None)
        with self.lock:
            self.jobs[job_id] = row, signal
            if len(self.jobs) > 1000:
                oldest = next(
                    (
                        key
                        for key, (item, _) in self.jobs.items()
                        if item["status"] in {"complete", "failed", "cancelled"}
                    ),
                    None,
                )
                if oldest:
                    del self.jobs[oldest]

        def update(**kwargs):
            with self.lock:
                row.update(kwargs)

        def progress(value, message):
            update(progress=value, message=message)

        def cancel():
            if signal.is_set():
                raise JobCancelled

        def run():
            try:
                cancel()
                update(status="running", message="Starting")
                result = function(progress, cancel)
                update(status="complete", progress=1.0, message="Complete", result=result)
            except JobCancelled:
                if on_cancel:
                    on_cancel()
                update(status="cancelled", message="Cancelled")
            except Exception as error:
                logger.exception("Job %s failed", job_id)
                update(status="failed", message=str(error), error=type(error).__name__)
            finally:
                self.slots.release()

        try:
            self.pool.submit(run)
        except BaseException:
            with self.lock:
                del self.jobs[job_id]
            self.slots.release()
            raise
        return self.get(job_id)

    def get(self, job_id, cancel=False):
        with self.lock:
            pair = self.jobs.get(job_id)
            if pair is None:
                return None
            row, signal = pair
            if cancel and row["status"] in {"queued", "running"}:
                signal.set()
                row["cancellation_requested"] = True
            return dict(row)

    def close(self):
        with self.lock:
            for row, signal in self.jobs.values():
                if row["status"] in {"queued", "running"}:
                    signal.set()
        self.pool.shutdown(wait=True)
