"""What a runner that starts one process per episode needs: a cap on episodes at once, and a process that ends
when its episode does."""

from __future__ import annotations

import asyncio
import contextlib
import os
import signal
import weakref
from collections.abc import Mapping, Sequence
from pathlib import Path

from honing.core import ContractError


class Slots:
    """At most ``limit`` episodes at once: ``async with slots():`` around each one.

    An asyncio semaphore belongs to the event loop that made it, and a campaign runs each gate in its own
    ``asyncio.run``, so every loop gets its own semaphore.
    """

    def __init__(self, limit: int) -> None:
        if type(limit) is not int or limit < 1:
            raise ContractError("concurrency must be a positive integer")
        self.limit = limit
        self._by_loop: weakref.WeakKeyDictionary[asyncio.AbstractEventLoop, asyncio.Semaphore] = (
            weakref.WeakKeyDictionary()
        )

    def __call__(self) -> asyncio.Semaphore:
        return self._by_loop.setdefault(asyncio.get_running_loop(), asyncio.Semaphore(self.limit))


async def run_logged(
    arguments: Sequence[str], *, cwd: Path, log: Path, environment: Mapping[str, str] | None = None
) -> int:
    """Run ``arguments`` with stdout and stderr written to ``log``, and return the exit code.

    When the episode is cancelled, as ``asyncio.gather`` does to the rest when one episode fails, the process is
    stopped too, so no match keeps calling the policy after its campaign gave up on it.
    """
    with log.open("wb") as out:
        process = await asyncio.create_subprocess_exec(
            *arguments,
            cwd=cwd,
            env={**os.environ, **(environment or {})},
            stdout=out,
            stderr=asyncio.subprocess.STDOUT,
        )
        try:
            return await process.wait()
        except BaseException:
            await stop(process)
            raise


def signal_group(pid: int, number: signal.Signals) -> None:
    """Send ``number`` to the process group ``pid`` leads, if it is still there.

    A group that has gone raises ProcessLookupError, and on macOS PermissionError once only zombies are left in it,
    as when the worker has just exited. Neither means the signal was needed.
    """
    with contextlib.suppress(ProcessLookupError, PermissionError):
        os.killpg(pid, number)


async def stop(process: asyncio.subprocess.Process, grace: float = 10.0) -> None:
    """Terminate ``process``, and kill it if it still runs ``grace`` seconds later."""
    if process.returncode is not None:
        return
    process.terminate()
    try:
        await asyncio.wait_for(process.wait(), grace)
    except asyncio.TimeoutError:  # the builtin TimeoutError only from Python 3.11
        process.kill()
        await process.wait()
