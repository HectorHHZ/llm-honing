"""signal_group: a process group that is gone is not an error, and anything else still raises."""

from __future__ import annotations

import os
import signal

import pytest

from honing.harness.processes import signal_group

pytestmark = pytest.mark.unit


@pytest.mark.parametrize("error", [ProcessLookupError, PermissionError])
def test_a_group_that_is_gone_or_only_zombies_is_left_alone(
    monkeypatch: pytest.MonkeyPatch, error: type[OSError]
) -> None:
    sent = []

    def killpg(pid: int, number: int) -> None:
        sent.append((pid, number))
        raise error

    monkeypatch.setattr(os, "killpg", killpg)
    signal_group(123, signal.SIGTERM)
    assert sent == [(123, signal.SIGTERM)]


def test_any_other_error_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    def killpg(pid: int, number: int) -> None:
        raise OSError("not a process group error")

    monkeypatch.setattr(os, "killpg", killpg)
    with pytest.raises(OSError, match="not a process group error"):
        signal_group(123, signal.SIGKILL)
