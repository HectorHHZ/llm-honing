"""A stand-in for coreutils ``timeout --kill-after K T COMMAND...`` where coreutils is missing (macOS).

Runs the command; past ``T`` seconds it sends TERM, past ``K`` more KILL, and exits 124 (137 when it
had to KILL), as coreutils does. Otherwise it exits with the command's code.
"""

from __future__ import annotations

import subprocess
import sys


def main() -> int:
    argv = sys.argv[1:]
    if argv[0] != "--kill-after":
        raise SystemExit("usage: timeout --kill-after K T COMMAND...")
    kill_after, limit, command = float(argv[1]), float(argv[2]), argv[3:]
    process = subprocess.Popen(command)
    try:
        return process.wait(limit)
    except subprocess.TimeoutExpired:
        process.terminate()
    try:
        process.wait(kill_after)
    except subprocess.TimeoutExpired:
        process.kill()
        process.wait()
        return 137
    return 124


if __name__ == "__main__":
    sys.exit(main())
