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

"""Serial tests of :func:`run_on_control_process` against a fake communicator.

These run in one process and cover the MPI branches that ``test_mpi.py`` exercises
for real, so that the coverage job, which does not run under ``mpirun``, measures
them.  :func:`run_on_control_process` does its own pickling, so the fake only needs to
move a length and a buffer of bytes between ranks.
"""

from __future__ import annotations

import pickle

import pytest
from qiskit_addon_sqd import processes
from qiskit_addon_sqd.processes import run_on_control_process


class _FakeComm:
    """Stands in for ``MPI.COMM_WORLD`` on one rank.

    On the root, what is sent is recorded in ``sent``.  Any other rank receives
    ``received``, which plays the root's send: an outcome to pickle, or bytes to pass
    on unchanged.
    """

    def __init__(self, received=None):
        self.received = received if isinstance(received, bytes) else pickle.dumps(received)
        self.sent = []

    def _is_root(self, root):
        return processes.process_index() == root

    def bcast(self, obj, root=0):
        return obj if self._is_root(root) else len(self.received)

    def Bcast(self, buf, root=0):
        if self._is_root(root):
            self.sent.append(bytes(buf))
        else:
            buf[:] = self.received

    def sent_outcomes(self):
        return [pickle.loads(data) for data in self.sent]


@pytest.fixture
def as_rank(monkeypatch):
    """Pretend to be ``rank`` of two MPI processes, communicating through ``comm``."""

    def _as_rank(rank, comm):
        monkeypatch.setattr(
            processes,
            "_process_group",
            processes._ProcessGroup(
                mpi_enabled=True, mpi_comm=comm, process_index=rank, process_count=2
            ),
        )

    return _as_rank


class UnpicklableError(Exception):
    """Fails ``pickle.dumps``: it holds a lambda."""

    def __init__(self, message):
        super().__init__(message)
        self.callback = lambda: None


class UnreconstructableError(Exception):
    """Pickles, but fails ``pickle.loads``: ``__init__`` takes two arguments, ``args`` holds one."""

    def __init__(self, stage, detail):
        super().__init__(f"{stage}: {detail}")
        self.stage, self.detail = stage, detail


class UnprintableError(UnpicklableError):
    """Fails ``pickle.dumps``, and ``str`` of it raises too."""

    def __str__(self):
        raise RuntimeError("no message")


def _raise(exc):
    raise exc


def test_serial_calls_func_directly():
    calls = []

    def func(*args, **kwargs):
        calls.append((args, kwargs))
        return [1, 2]

    assert run_on_control_process(func, 1, key="value") == [1, 2]
    assert calls == [((1,), {"key": "value"})]


def test_serial_raises_the_exception_itself():
    exc = ValueError("serial")
    with pytest.raises(ValueError) as info:
        run_on_control_process(_raise, exc)
    assert info.value is exc


def test_control_process_returns_the_broadcast_value(as_rank):
    comm = _FakeComm()
    as_rank(0, comm)
    calls = []

    def func(*args, **kwargs):
        calls.append((args, kwargs))
        return {"energy": -1.5}

    assert run_on_control_process(func, 3, key="value") == {"energy": -1.5}
    assert calls == [((3,), {"key": "value"})]
    assert comm.sent_outcomes() == [(True, {"energy": -1.5})]


def test_control_process_raises_a_copy_chained_from_the_original(as_rank):
    as_rank(0, _FakeComm())
    exc = ValueError("control")
    with pytest.raises(ValueError, match=r"^control$") as info:
        run_on_control_process(_raise, exc)
    assert info.value is not exc
    assert info.value.__cause__ is exc


@pytest.mark.parametrize(
    "exc",
    [
        UnpicklableError("refine: deliberate failure"),
        UnreconstructableError("refine", "deliberate failure"),
    ],
    ids=["pickle-fails", "unpickle-fails"],
)
def test_control_process_substitutes_an_exception_pickle_cannot_round_trip(as_rank, exc):
    comm = _FakeComm()
    as_rank(0, comm)
    with pytest.raises(RuntimeError) as info:
        run_on_control_process(_raise, exc)
    message = str(info.value)
    assert f"{__name__}.{type(exc).__qualname__}" in message
    assert "refine: deliberate failure" in message
    assert info.value.__cause__ is exc
    [(ok, sent)] = comm.sent_outcomes()
    assert not ok
    assert type(sent) is RuntimeError


def test_substitute_survives_an_exception_whose_message_raises(as_rank):
    as_rank(0, _FakeComm())
    exc = UnprintableError("ignored")
    with pytest.raises(RuntimeError, match="<message unavailable>") as info:
        run_on_control_process(_raise, exc)
    assert info.value.__cause__ is exc


def test_control_process_substitutes_a_return_value_pickle_cannot_send(as_rank):
    comm = _FakeComm()
    as_rank(0, comm)
    with pytest.raises(RuntimeError, match=r"builtins\.function returned on the control") as info:
        run_on_control_process(lambda: lambda: None)
    assert info.value.__cause__ is not None
    [(ok, sent)] = comm.sent_outcomes()
    assert not ok
    assert type(sent) is RuntimeError


def test_substitute_survives_a_return_value_whose_pickle_error_message_raises(as_rank):
    class Unpicklable:
        def __reduce__(self):
            raise UnprintableError("ignored")

    comm = _FakeComm()
    as_rank(0, comm)
    with pytest.raises(RuntimeError, match="<message unavailable>") as info:
        run_on_control_process(Unpicklable)
    assert isinstance(info.value.__cause__, UnprintableError)
    [(ok, sent)] = comm.sent_outcomes()
    assert not ok
    assert type(sent) is RuntimeError


def test_control_process_reports_a_return_value_pickle_cannot_reconstruct(as_rank):
    as_rank(0, _FakeComm())
    with pytest.raises(RuntimeError, match="could not be unpickled") as info:
        run_on_control_process(lambda: UnreconstructableError("stage", "detail"))
    assert isinstance(info.value.__cause__, TypeError)


def test_other_process_reports_a_payload_pickle_cannot_reconstruct(as_rank):
    as_rank(1, _FakeComm(received=pickle.dumps((True, UnreconstructableError("a", "b")))))
    with pytest.raises(RuntimeError, match="could not be unpickled") as info:
        run_on_control_process(lambda: None)
    assert isinstance(info.value.__cause__, TypeError)


def test_other_process_returns_the_broadcast_value_without_calling_func(as_rank):
    as_rank(1, _FakeComm(received=(True, [4, 5])))

    def func():
        raise AssertionError("func must run on the control process only")

    assert run_on_control_process(func) == [4, 5]


def test_other_process_raises_the_broadcast_exception(as_rank):
    as_rank(1, _FakeComm(received=(False, ValueError("from control"))))

    def func():
        raise AssertionError("func must run on the control process only")

    with pytest.raises(ValueError, match=r"^from control$") as info:
        run_on_control_process(func)
    assert info.value.__cause__ is None


def test_serial_broadcast_returns_its_argument():
    obj = object()
    assert processes.broadcast(obj) is obj


def test_serial_process_group_is_one_control_process():
    assert not processes.is_mpi_execution()
    assert processes.process_count() == 1
    assert processes.process_index() == 0
    assert processes.is_control_process()


def test_broadcast_goes_through_the_communicator(as_rank):
    as_rank(0, _FakeComm())
    assert processes.broadcast("sent") == "sent"


class _InterruptsWhilePickling:
    """Pickling it raises KeyboardInterrupt, as a Ctrl-C during a large dumps would."""

    def __reduce__(self):
        raise KeyboardInterrupt


class UnpicklableKeyboardInterrupt(KeyboardInterrupt):
    def __init__(self):
        super().__init__()
        self.callback = lambda: None


class UnpicklableSystemExit(SystemExit):
    def __init__(self, code):
        super().__init__(code)
        self.callback = lambda: None


class UnpicklableBaseException(BaseException):
    def __init__(self, message):
        super().__init__(message)
        self.callback = lambda: None


def test_ctrl_c_while_pickling_a_return_value_stays_a_keyboard_interrupt(as_rank):
    comm = _FakeComm()
    as_rank(0, comm)
    with pytest.raises(KeyboardInterrupt) as info:
        run_on_control_process(_InterruptsWhilePickling)
    assert type(info.value) is KeyboardInterrupt
    assert isinstance(info.value.__cause__, KeyboardInterrupt)
    [(ok, sent)] = comm.sent_outcomes()
    assert not ok
    assert type(sent) is KeyboardInterrupt


@pytest.mark.parametrize(
    ("exc", "expected_type", "expected_args"),
    [
        (UnpicklableKeyboardInterrupt(), KeyboardInterrupt, ()),
        (UnpicklableSystemExit(3), SystemExit, (3,)),
        (UnpicklableSystemExit(object()), SystemExit, (1,)),
        (UnpicklableBaseException("exotic"), BaseException, None),
    ],
    ids=["keyboard-interrupt", "system-exit", "system-exit-odd-code", "base-exception"],
)
def test_an_interruption_pickle_cannot_send_stays_an_interruption(
    as_rank, exc, expected_type, expected_args
):
    comm = _FakeComm()
    as_rank(0, comm)
    with pytest.raises(BaseException) as info:
        run_on_control_process(_raise, exc)
    assert type(info.value) is expected_type
    assert not isinstance(info.value, Exception)
    if expected_args is not None:
        assert info.value.args == expected_args
    else:
        assert "exotic" in str(info.value)
    assert info.value.__cause__ is exc
    [(ok, sent)] = comm.sent_outcomes()
    assert not ok
    assert type(sent) is expected_type
