# This code is a Qiskit project.
#
# (C) Copyright IBM 2026.
#
# This code is licensed under the Apache License, Version 2.0. You may
# obtain a copy of this license in the LICENSE.txt file in the root directory
# of this source tree or at http://www.apache.org/licenses/LICENSE-2.0.
#
# Any modifications or derivative works of this code must retain this
# copyright notice, and modified files need to carry a notice indicating
# that they have been altered from the originals.

"""Support for collective multi-process execution.

This module exists to support coordinated parallel execution across multiple
isolated processes, with explicit global synchronization and communication
(e.g., MPI-style SPMD collectives).

The current implementation relies on MPI, but the public interface is designed
to support other collective-execution backends in the future.
"""

from __future__ import annotations

import os
import pickle
from dataclasses import dataclass
from typing import Any, Callable, ParamSpec, TypeVar, cast


@dataclass(frozen=True)
class _ProcessGroup:
    mpi_enabled: bool = False
    mpi_comm: int | None = None
    process_index: int = 0
    process_count: int = 1


def _detect_mpi() -> _ProcessGroup:
    """Automatically detect if running under MPI and return state.

    This function is called at module import time to detect MPI environment.
    It checks for common MPI environment variables and attempts to import mpi4py
    if they are detected.
    """
    # Check for common MPI environment variables
    mpi_env_vars = [
        "OMPI_COMM_WORLD_SIZE",  # OpenMPI
        "PMI_SIZE",  # Intel MPI, MPICH
        "SLURM_NTASKS",  # SLURM
        "MPI_LOCALNRANKS",  # IBM Spectrum MPI
    ]

    mpi_detected = any(var in os.environ for var in mpi_env_vars)

    if not mpi_detected:
        # single-process default
        return _ProcessGroup()

    try:
        from mpi4py import MPI
    except ImportError:
        # mpi4py not available, return single-process default
        return _ProcessGroup()

    comm = MPI.COMM_WORLD

    return _ProcessGroup(
        mpi_enabled=True,
        mpi_comm=comm,
        process_index=comm.Get_rank(),
        process_count=comm.Get_size(),
    )


def is_mpi_execution() -> bool:
    """Check if running in MPI mode.

    Returns:
       ``True`` if MPI is detected.
    """
    return _process_group.mpi_enabled


def _get_comm():
    """Get the MPI communicator.

    Returns:
        MPI communicator if distributed mode is enabled, ``None`` otherwise.
    """
    return _process_group.mpi_comm


def process_index() -> int:
    """Get the index of the current process.

    Returns:
        Process index (0 for the control process).
    """
    return _process_group.process_index


def process_count() -> int:
    """Get the total number of collective processes.

    Returns:
        Number of collective processes (1 if not in distributed mode).
    """
    return _process_group.process_count


def is_control_process() -> bool:
    """Return ``True`` if the current process is the control process.

    Returns:
        ``True`` if this is rank 0 or if not in distributed mode.
    """
    return process_index() == 0


def broadcast(obj: Any, root: int = 0) -> Any:
    """Broadcast a picklable object to all processes.

    Args:
        obj: Object to broadcast (only used on the root process).
        root: Root process index (default: 0 = broadcast from the control process).

    Returns:
        The broadcasted object on all ranks.
    """
    if not is_mpi_execution():
        return obj

    comm = _get_comm()
    return comm.bcast(obj, root=root)


_P = ParamSpec("_P")
_T = TypeVar("_T")


def run_on_control_process(func: Callable[_P, _T], /, *args: _P.args, **kwargs: _P.kwargs) -> _T:
    """Run a computation on the control process and give every process its outcome.

    Calls ``func(*args, **kwargs)`` on the control process only and broadcasts its
    return value to every process.  If ``func`` raises, the exception is re-raised on
    every process rather than on the control process alone.

    Use this for any step that has no distributed implementation.  Calling ``func``
    under :func:`is_control_process` and broadcasting the result directly leaves the
    other processes waiting in a broadcast that a failing control process never
    reaches, and MPI matches broadcasts by program order rather than by call site, so
    whichever broadcast the control process issues next is the one they receive.

    An exception or return value that ``pickle`` cannot round-trip is replaced by a
    :class:`RuntimeError`, raised on every process.  An interruption, such as
    :class:`KeyboardInterrupt` or :class:`SystemExit`, is replaced by a fresh instance of
    its built-in kind instead, so that ``except Exception`` cannot swallow it.  On the
    control process the original error is chained onto the replacement.

    Every process must call this, since it contains collective operations.  It is the
    calling process's rank, not any argument, that decides whether ``func`` runs here.

    Args:
        func: The computation.  Run on the control process only, so it and its
            arguments may depend on values that only that process has.
        args: Positional arguments for ``func``.
        kwargs: Keyword arguments for ``func``.

    Returns:
        Whatever ``func`` returned, on every process.  Under MPI, every process receives
        a copy, the control process included, so the value shares no objects with
        anything ``func`` or its arguments still refer to.  In serial execution, it is
        the object ``func`` returned.  Code meant to run both ways must not rely on the
        returned value aliasing anything else.

    Raises:
        BaseException: Whatever ``func`` raised, on every process.
        RuntimeError: In place of an exception or return value from ``func`` that
            ``pickle`` cannot round-trip, unless an interruption is involved.
    """
    if not is_mpi_execution():
        return func(*args, **kwargs)

    # The outcome is pickled here rather than inside comm.bcast, so that a failure to
    # pickle it can be caught and replaced before anything is sent. Inside comm.bcast it
    # would raise on the control process alone and leave the others waiting.
    data: bytes | None = None
    cause: BaseException | None = None
    if is_control_process():
        outcome: tuple[bool, Any]
        try:
            outcome = (True, func(*args, **kwargs))
        except BaseException as exc:
            # Includes KeyboardInterrupt and SystemExit: under MPI, a Ctrl-C on the
            # control process must not leave the others waiting either.
            cause = exc
            outcome = (False, _sendable(exc))
        try:
            data = pickle.dumps(outcome, protocol=pickle.HIGHEST_PROTOCOL)
        except BaseException as exc:
            # Usually a return value that cannot be pickled, but a Ctrl-C while pickling
            # a large one lands here too, and must not leave the others waiting either.
            cause = exc
            verb = "returned" if outcome[0] else "raised"
            stand_in = _stand_in(
                exc,
                None,
                f"{_type_name(outcome[1])} {verb} on the control process could not be sent "
                f"to the other processes: {_message(exc)}",
            )
            data = pickle.dumps((False, stand_in), protocol=pickle.HIGHEST_PROTOCOL)

    # Every process runs the same code and unpickles the same bytes, the control process
    # included, so a failure to unpickle happens everywhere or nowhere. A successful
    # outcome therefore gives every process a copy of the same value, and a failed one
    # gives every process a copy of the same exception, so a caller's `except` runs on
    # all of them or none.
    received = _broadcast_bytes(data)
    try:
        ok, payload = pickle.loads(received)
    except Exception as exc:
        raise RuntimeError(
            f"the value returned on the control process could not be unpickled: {exc}"
        ) from exc
    if not ok:
        # Pickle does not carry __cause__, so the other processes raise the copy alone,
        # with the control process's message.
        raise payload from cause
    return cast("_T", payload)


def _broadcast_bytes(data: bytes | None) -> bytes | bytearray:
    """Broadcast ``data`` from the control process, without pickling it again.

    ``comm.bcast`` would pickle the bytes object, copying it.  Broadcasting the length
    and then the buffer costs a second collective instead, which for a large payload is
    much cheaper than the copy.
    """
    comm = _get_comm()
    size = comm.bcast(None if data is None else len(data), root=0)
    if is_control_process():
        comm.Bcast(data, root=0)
        return cast(bytes, data)
    buf = bytearray(size)
    comm.Bcast(buf, root=0)
    return buf


def _message(exc: BaseException) -> str:
    """Return ``str(exc)``, or a placeholder if that raises.

    On the control process before the broadcast, anything raised strands the other
    processes, so even a message is read defensively.
    """
    try:
        return str(exc)
    except Exception:
        return "<message unavailable>"


def _type_name(obj: object) -> str:
    obj_type = type(obj)
    return f"{obj_type.__module__}.{obj_type.__qualname__}"


def _sendable(exc: BaseException) -> BaseException:
    """Return ``exc`` if ``pickle`` can round-trip it, or a stand-in for it.

    Checked here, on an error path where it costs nothing, so that the substitute can
    carry the type and message of ``exc``.  A failure while pickling or unpickling the
    whole outcome could report only the pickle error.

    Args:
        exc: The exception the control process's computation raised.

    Returns:
        ``exc`` itself, or a substitute that is known to pickle.
    """
    try:
        pickle.loads(pickle.dumps(exc, protocol=pickle.HIGHEST_PROTOCOL))
    except BaseException as failure:
        return _stand_in(
            failure,
            exc,
            f"{_type_name(exc)} raised on the control process could not be sent to the "
            f"other processes: {_message(exc)}",
        )
    return exc


def _stand_in(failure: BaseException, raised: BaseException | None, message: str) -> BaseException:
    """Return a picklable exception to send in place of something that could not be sent.

    An interruption, meaning a :class:`BaseException` that is not an :class:`Exception`,
    must stay one, so that an ``except Exception`` clause cannot swallow a Ctrl-C.  If
    either ``failure`` or the exception ``raised`` is an interruption, the stand-in is a
    fresh instance of its built-in kind.  Otherwise it is a :class:`RuntimeError`
    carrying ``message``.

    Args:
        failure: What went wrong while pickling.
        raised: The exception being sent, or ``None`` if a return value was.
        message: The message for a :class:`RuntimeError` stand-in.
    """
    for candidate in (failure, raised):
        if candidate is None or isinstance(candidate, Exception):
            continue
        if isinstance(candidate, SystemExit):
            # The code decides the exit status, so keep it when it is a plain value. A
            # subclass of int or str could fail to pickle in turn.
            code = candidate.code
            return SystemExit(code if code is None or type(code) in (int, bool, str) else 1)
        for kind in (KeyboardInterrupt, GeneratorExit):
            if isinstance(candidate, kind):
                return kind()
        return BaseException(message)
    return RuntimeError(message)


def barrier() -> None:
    """Synchronize all processes.

    This is a no-op if not in distributed mode.
    """
    if is_mpi_execution():
        comm = _get_comm()
        comm.Barrier()


# Automatically detect MPI at module import time
_process_group = _detect_mpi()

# Made with Bob
