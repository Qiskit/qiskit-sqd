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
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, ParamSpec, TypeVar, cast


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

    An exception that ``pickle`` cannot round-trip is replaced by a
    :class:`RuntimeError` carrying its type and message, raised on every process.  On
    the control process the original is chained onto it.

    Every process must call this, since it contains a collective operation.  It is the
    calling process's rank, not any argument, that decides whether ``func`` runs here.

    Args:
        func: The computation.  Run on the control process only, so it and its
            arguments may depend on values that only that process has.
        args: Positional arguments for ``func``.
        kwargs: Keyword arguments for ``func``.

    Returns:
        Whatever ``func`` returned, on every process.

    Raises:
        BaseException: Whatever ``func`` raised, on every process.
        RuntimeError: In place of an exception from ``func`` that ``pickle`` cannot
            round-trip.
    """
    if not is_mpi_execution():
        return func(*args, **kwargs)

    # One broadcast, reached by every process on every path. Writing the root and
    # non-root sides as separate calls in separate branches is what made the bug this
    # function prevents possible, so the outcome is assembled first and sent once.
    outcome: tuple[bool, Any] = (True, None)
    cause: BaseException | None = None
    if is_control_process():
        try:
            outcome = (True, func(*args, **kwargs))
        except BaseException as exc:
            # Includes KeyboardInterrupt and SystemExit: under MPI, a Ctrl-C on the
            # control process must not leave the others waiting either.
            cause = exc
            outcome = (False, _sendable(exc))

    # comm.bcast unpickles on every process, the root included, so every process
    # raises a copy of the same type, and a caller's `except` runs on all of them or
    # none. On the control process the original is chained onto the copy, which keeps
    # its traceback reachable. Pickle does not carry __cause__, so the other processes
    # raise the copy alone, with the control process's message.
    ok, payload = broadcast(outcome, root=0)
    if not ok:
        raise payload from cause
    return cast("_T", payload)


def _sendable(exc: BaseException) -> BaseException:
    """Return ``exc`` if it survives a broadcast, or a :class:`RuntimeError` standing in for it.

    ``comm.bcast`` pickles on the root before it issues any MPI call, so a failure to
    pickle would raise on the control process alone and strand the others in the hang
    :func:`run_on_control_process` exists to prevent.  A failure to unpickle would
    raise on every process, but as a pickle error with no trace of ``exc``.  Both
    directions are therefore checked here, which costs nothing on an error path.

    Args:
        exc: The exception the control process's computation raised.

    Returns:
        ``exc`` itself, or a substitute that is known to pickle.
    """
    try:
        pickle.loads(pickle.dumps(exc))
    except Exception:
        # Anything raised here would strand the other processes, so even the message
        # is read defensively.
        try:
            message = str(exc)
        except Exception:
            message = "<message unavailable>"
        exc_type = type(exc)
        return RuntimeError(
            f"{exc_type.__module__}.{exc_type.__qualname__} raised on the control process "
            f"could not be sent to the other processes: {message}"
        )
    return exc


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
