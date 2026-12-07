#!/bin/bash
# Build the environment the slime agent worker runs in (honing/backends/slime/agent_worker.py), off Slime's image.
#
# Slime's adapter and harness import torch, and Slime does not pip-install on macOS, so this makes a venv with
# CPU torch and the few packages slime.agent imports, and puts a full checkout of Slime at the pinned commit
# next to it (the agent package needs slime/utils too). The interpreter is picked for this machine's
# architecture: on an Apple Silicon Mac, a Python 3.12 built for x86_64 runs under Rosetta and gets torch 2.2,
# the last release for that platform, which then fails against NumPy 2. The commit is read from pyproject's
# runtime group, so it cannot drift from the pin.
#
# With --tool-parsers it also installs SGLang's tool-call and reasoning parsers, which slime's adapter imports when
# the episode sets ``tool_parser`` or ``reasoning_parser`` (slime/agent/parsing.py). SGLang goes in without its
# dependencies (they would pull CUDA), and only what its parsers import is added, at versions that hold the pins
# above. Linux only: SGLang publishes no macOS wheel.
#
#   scripts/setup-slime-agent-env.sh [--tool-parsers] DEST
#   export HONING_SLIME_AGENT_ENV=DEST   # DEST/env/bin/python, with DEST/slime on PYTHONPATH
set -euo pipefail
TOOL_PARSERS=0
if [ "${1:-}" = --tool-parsers ]; then TOOL_PARSERS=1; shift; fi
DEST="${1:?usage: scripts/setup-slime-agent-env.sh [--tool-parsers] DEST}"
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PIN="$(sed -n 's|.*slime\.git@\([0-9a-f]\{40\}\).*|\1|p' "${REPO_ROOT}/pyproject.toml")"
[ "${#PIN}" -eq 40 ] || { echo "no 40-character slime commit in pyproject.toml" >&2; exit 1; }

case "$(uname -s)-$(uname -m)" in
  Darwin-arm64) PYTHON=cpython-3.12-macos-aarch64-none; MACHINE=arm64 ;;
  Linux-x86_64) PYTHON=cpython-3.12-linux-x86_64-gnu; MACHINE=x86_64 ;;
  Linux-aarch64) PYTHON=cpython-3.12-linux-aarch64-gnu; MACHINE=aarch64 ;;
  *) echo "no slime agent environment for $(uname -s)-$(uname -m)" >&2; exit 1 ;;
esac
if [ "${TOOL_PARSERS}" = 1 ] && [ "$(uname -s)" != Linux ]; then
  echo "--tool-parsers needs Linux: SGLang has no wheel for $(uname -s)" >&2
  exit 1
fi
# PyPI's Linux torch wheels bundle CUDA; the CPU build is enough to import slime's types.
TORCH_INDEX=()
if [ "$(uname -s)" = Linux ]; then TORCH_INDEX=(--index-url https://download.pytorch.org/whl/cpu); fi

mkdir -p "${DEST}"
uv venv --quiet --clear --python "${PYTHON}" "${DEST}/env"
GOT="$("${DEST}/env/bin/python" -c 'import platform; print(platform.machine())')"
[ "${GOT}" = "${MACHINE}" ] || { echo "${DEST}/env runs on ${GOT}, not ${MACHINE}" >&2; exit 1; }
VIRTUAL_ENV="${DEST}/env" uv pip install --quiet ${TORCH_INDEX[@]+"${TORCH_INDEX[@]}"} torch==2.14.1
# transformers and numpy as Slime's image has them at the pin: SGLang v0.5.15.post1 (the image's base,
# docker/Dockerfile:1-2) pins transformers==5.12.1, and docker/Dockerfile:109 pins numpy==1.26.4 for Megatron.
VIRTUAL_ENV="${DEST}/env" uv pip install --quiet \
  transformers==5.12.1 tokenizers==0.22.2 aiohttp==3.14.5 httpx==0.28.1 numpy==1.26.4

if [ "${TOOL_PARSERS}" = 1 ]; then
  VIRTUAL_ENV="${DEST}/env" uv pip install --quiet --no-deps sglang==0.5.21
  # What sglang.srt.function_call and sglang.srt.parser import (sglang/__init__ needs triton once transformers is
  # present), resolved on Linux with the pins above restated so nothing moves them.
  VIRTUAL_ENV="${DEST}/env" uv pip install --quiet ${TORCH_INDEX[@]+--extra-index-url "${TORCH_INDEX[1]}"} \
    --index-strategy unsafe-best-match \
    torch==2.14.1 transformers==5.12.1 tokenizers==0.22.2 aiohttp==3.14.5 httpx==0.28.1 numpy==1.26.4 \
    ipython==9.19.1 msgspec==0.23.0 openai==3.62.2 orjson==3.13.0 packaging==26.4 partial-json-parser==0.2.1.1.post7 \
    pillow==13.0.0 psutil==7.2.2 pybase64==1.5.2 pydantic==2.14.4 pyzmq==27.3.0 requests==2.34.2 \
    starlette==1.10.0 tqdm==4.70.1 triton==3.9.0 xgrammar==0.2.9
  "${DEST}/env/bin/python" -c \
    'from sglang.srt.function_call.function_call_parser import FunctionCallParser; import sglang.srt.parser.reasoning_parser'
fi

if [ ! -d "${DEST}/slime/.git" ]; then git -C "${DEST}" init -q slime; fi
git -C "${DEST}/slime" fetch -q --depth 1 https://github.com/THUDM/slime.git "${PIN}"
git -C "${DEST}/slime" checkout -q --force FETCH_HEAD
FETCHED="$(git -C "${DEST}/slime" rev-parse HEAD)"
[ "${FETCHED}" = "${PIN}" ] || { echo "fetched ${FETCHED}, expected ${PIN}" >&2; exit 1; }

PYTHONPATH="${DEST}/slime" "${DEST}/env/bin/python" -c \
  'import slime.agent.adapters, slime.agent.aiohttp_threaded, slime.agent.harness, slime.agent.sandbox'
echo "slime agent environment at ${DEST}: slime ${PIN}, $("${DEST}/env/bin/python" -c 'import torch; print("torch", torch.__version__)')"
