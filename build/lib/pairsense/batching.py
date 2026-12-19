"""Micro-batching scheduler for inference.

Each request submits one pair; the background worker coalesces everything that
arrives within ``max_wait_ms`` (or up to ``max_batch`` pairs) and runs a single
model call.  This is what makes a small GPU economically viable: throughput is
set by batch size, while single-request latency stays close to one forward
pass.
"""

from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass

from .metrics import BATCH_SIZE, INFLIGHT, QUEUE_DEPTH
from .models import BatchResult, Ladder

logger = logging.getLogger(__name__)


class QueueFull(RuntimeError):
    pass


@dataclass
class _Job:
    text1: str
    text2: str
    future: asyncio.Future


class Batcher:
    def __init__(
        self,
        ladder: Ladder,
        *,
        max_batch: int = 32,
        max_wait_ms: float = 8.0,
        max_inflight: int = 256,
        workers: int = 1,
        request_timeout_s: float = 2.5,
    ):
        self.ladder = ladder
        self.max_batch = max(1, max_batch)
        self.max_wait_s = max(0.0, max_wait_ms / 1000.0)
        self.max_inflight = max(1, max_inflight)
        self.workers = max(1, workers)
        self.request_timeout_s = request_timeout_s
        self._queue: asyncio.Queue[_Job] | None = None
        self._tasks: list[asyncio.Task] = []

    async def start(self) -> None:
        self._queue = asyncio.Queue(maxsize=self.max_inflight)
        for i in range(self.workers):
            self._tasks.append(asyncio.create_task(self._run_loop(i), name=f"inference-worker-{i}"))
        logger.info(
            "batcher started: workers=%d max_batch=%d max_wait_ms=%.1f max_inflight=%d",
            self.workers,
            self.max_batch,
            self.max_wait_s * 1000,
            self.max_inflight,
        )

    async def stop(self) -> None:
        for task in self._tasks:
            task.cancel()
        await asyncio.gather(*self._tasks, return_exceptions=True)
        self._tasks.clear()
        logger.info("batcher stopped")

    async def submit(self, text1: str, text2: str):
        if self._queue is None:
            raise RuntimeError("batcher not started")
        loop = asyncio.get_running_loop()
        future: asyncio.Future = loop.create_future()
        job = _Job(text1, text2, future)
        try:
            self._queue.put_nowait(job)
        except asyncio.QueueFull as exc:
            raise QueueFull("inference queue is full") from exc
        INFLIGHT.inc()
        QUEUE_DEPTH.set(self._queue.qsize())
        try:
            return await asyncio.wait_for(future, timeout=self.request_timeout_s)
        finally:
            INFLIGHT.dec()
            if self._queue is not None:
                QUEUE_DEPTH.set(self._queue.qsize())

    async def _run_loop(self, worker_id: int) -> None:
        assert self._queue is not None
        while True:
            try:
                first = await self._queue.get()
            except asyncio.CancelledError:
                return
            batch = [first]
            deadline = asyncio.get_running_loop().time() + self.max_wait_s
            while len(batch) < self.max_batch:
                remaining = deadline - asyncio.get_running_loop().time()
                if remaining <= 0:
                    break
                try:
                    batch.append(await asyncio.wait_for(self._queue.get(), timeout=remaining))
                except asyncio.TimeoutError:
                    break
                except asyncio.CancelledError:
                    self._fail(batch, asyncio.CancelledError())
                    return
            QUEUE_DEPTH.set(self._queue.qsize())
            BATCH_SIZE.observe(len(batch))
            text1 = [job.text1 for job in batch]
            text2 = [job.text2 for job in batch]
            try:
                result: BatchResult = await asyncio.to_thread(self.ladder.predict_proba, text1, text2)
                for index, job in enumerate(batch):
                    if not job.future.done():
                        # Give each request its own row so concurrent callers never
                        # observe another pair's probabilities.
                        job.future.set_result(
                            BatchResult(
                                result.probs[index : index + 1],
                                result.tier,
                                result.model_id,
                                result.degraded,
                            )
                        )
            except Exception as exc:  # noqa: BLE001
                logger.exception("inference batch failed (worker=%d, size=%d)", worker_id, len(batch))
                for job in batch:
                    if not job.future.done():
                        job.future.set_exception(exc)
            finally:
                for _ in batch:
                    self._queue.task_done()

    @staticmethod
    def _fail(batch: list[_Job], exc: BaseException) -> None:
        for job in batch:
            if not job.future.done():
                job.future.set_exception(exc)
