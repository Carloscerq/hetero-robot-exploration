"""One solve at a time, off the executor thread, against a cycle deadline.

The executor thread builds immutable inputs and calls :meth:`SolveWorker.start`;
a worker thread runs the solve; a node timer collects it with :meth:`poll`.
A deadline miss keeps the previous plan and is reported. No rclpy.

The ALNS has its own search budget (``SolveInputs.deadline_s``); the cycle
deadline here covers the whole replan.
"""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field, replace
from typing import Any, Callable

__all__ = ["Completed", "SolveWorker"]


@dataclass
class Completed:
    """A finished solve, as :meth:`SolveWorker.poll` hands it back."""

    seq: int
    tag: str
    outputs: Any | None
    error: BaseException | None
    wall_s: float
    late: bool
    """The cycle deadline passed before the solve finished."""
    cancelled: bool
    """A cancel was requested (at the miss, or by :meth:`SolveWorker.cancel`)."""
    context: dict = field(default_factory=dict)


@dataclass
class _Job:
    seq: int
    tag: str
    deadline_s: float | None
    started: float
    cancel: threading.Event
    context: dict
    done: threading.Event = field(default_factory=threading.Event)
    outputs: Any | None = None
    error: BaseException | None = None
    finished: float = 0.0
    missed: bool = False


class SolveWorker:
    """Runs ``solve_fn(inputs)`` on a thread; one at a time.

    ``inputs.cancel`` is replaced by this job's predicate so the ALNS can stop
    early. Only the search is cancellable.
    """

    def __init__(
        self,
        solve_fn: Callable[[Any], Any],
        *,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._solve_fn = solve_fn
        self._clock = clock
        self._job: _Job | None = None
        self._seq = 0
        self.misses = 0
        self.started = 0
        self.completed = 0

    @property
    def busy(self) -> bool:
        return self._job is not None

    def elapsed(self) -> float:
        return 0.0 if self._job is None else self._clock() - self._job.started

    def start(
        self,
        inputs: Any,
        *,
        deadline_s: float | None,
        tag: str = "",
        context: dict | None = None,
    ) -> int | None:
        """Start a solve; ``None`` if one is already running.

        ``deadline_s`` is the cycle deadline (``None`` disables it). ``context`` is
        passed through to :class:`Completed`.
        """
        if self._job is not None:
            return None
        self._seq += 1
        cancel = threading.Event()
        job = _Job(
            seq=self._seq,
            tag=tag,
            deadline_s=deadline_s,
            started=self._clock(),
            cancel=cancel,
            context=dict(context or {}),
        )
        if hasattr(inputs, "__dataclass_fields__") and "cancel" in inputs.__dataclass_fields__:
            inputs = replace(inputs, cancel=cancel.is_set)
        self._job = job
        self.started += 1
        threading.Thread(
            target=self._run, args=(job, inputs), name=f"solve-{job.seq}", daemon=True
        ).start()
        return job.seq

    def check_deadline(self) -> bool:
        """``True`` exactly once, when the running solve passes its deadline. Also
        requests the cancel.
        """
        job = self._job
        if job is None or job.missed or job.deadline_s is None or job.done.is_set():
            return False
        if self._clock() - job.started <= job.deadline_s:
            return False
        job.missed = True
        job.cancel.set()
        self.misses += 1
        return True

    def poll(self) -> Completed | None:
        """The finished solve, once; ``None`` while running or idle."""
        job = self._job
        if job is None or not job.done.is_set():
            return None
        self._job = None
        self.completed += 1
        wall = job.finished - job.started
        late = job.missed or (job.deadline_s is not None and wall > job.deadline_s)
        if late and not job.missed:
            # Finished past the deadline between two checks: still a miss.
            job.missed = True
            self.misses += 1
        return Completed(
            seq=job.seq,
            tag=job.tag,
            outputs=job.outputs,
            error=job.error,
            wall_s=wall,
            late=late,
            cancelled=job.cancel.is_set(),
            context=job.context,
        )

    def cancel(self) -> None:
        if self._job is not None:
            self._job.cancel.set()

    def join(self, timeout: float | None = None) -> bool:
        """Wait for the running solve (shutdown). ``True`` if none is left."""
        job = self._job
        return True if job is None else job.done.wait(timeout)

    def _run(self, job: _Job, inputs: Any) -> None:
        try:
            job.outputs = self._solve_fn(inputs)
        except BaseException as exc:  # reported, never raised on a thread
            job.error = exc
        finally:
            job.finished = self._clock()
            job.done.set()
