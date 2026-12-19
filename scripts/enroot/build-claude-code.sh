#!/bin/bash
# Build the Claude Code agent image for EnrootSandbox (honing/backends/enroot/sandbox.py) as a squashfs file, on a
# machine with enroot and no Docker daemon:
#
#   scripts/enroot/build-claude-code.sh OUT.sqsh
#
# It is integrations/claude-code/Dockerfile's image, built without Docker: the same Debian base, pinned by the same
# digest (enroot checks every layer's sha256), the same Node and Claude Code versions and Node checksums, all read from
# that Dockerfile so the two cannot drift. Three things are added for enroot: socat and iproute2 (the sandbox's egress
# forwarder, and bringing up the loopback of its network namespace), and two users. An enroot sandbox maps one uid, the
# caller's, to root, so `agent` (user and group) is uid 0 there: the only uid slime's `chown -R agent:agent`, run as
# root, can give files to. The agent's commands run as uid 1000 in a user namespace of their own (EnrootSandbox's
# AGENT_UID), which maps back to that root; `honing-agent` names uid 1000, with agent's home, for its own lookups.
#
# The image is about 1 GB unpacked; the build works under ENROOT_BUILD_DIR (default /tmp), which must be node-local
# disk with that much room, and needs the network (Docker Hub, Debian's mirrors, nodejs.org, npm).
set -euo pipefail
OUT="${1:?usage: scripts/enroot/build-claude-code.sh OUT.sqsh}"
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
DOCKERFILE="${REPO_ROOT}/integrations/claude-code/Dockerfile"

pinned() { sed -n "$1" "${DOCKERFILE}" | head -1; }
DIGEST="$(pinned 's|^FROM debian:bookworm-slim@sha256:\([0-9a-f]\{64\}\)$|\1|p')"
NODE_VERSION="$(pinned 's|^ARG NODE_VERSION=\(.*\)$|\1|p')"
CLAUDE_CODE_VERSION="$(pinned 's|^ARG CLAUDE_CODE_VERSION=\(.*\)$|\1|p')"
NODE_SUM_X64="$(pinned 's|.*amd64) arch=x64; sum=\([0-9a-f]\{64\}\) .*|\1|p')"
NODE_SUM_ARM64="$(pinned 's|.*arm64) arch=arm64; sum=\([0-9a-f]\{64\}\) .*|\1|p')"
for name in DIGEST NODE_VERSION CLAUDE_CODE_VERSION NODE_SUM_X64 NODE_SUM_ARM64; do
  [ -n "${!name}" ] || { echo "cannot read ${name} from ${DOCKERFILE}" >&2; exit 1; }
done

WORK="$(mktemp -d "${ENROOT_BUILD_DIR:-/tmp}/honing-claude-code.XXXXXX")"
NAME="honing-claude-code-build-$$"
export ENROOT_CACHE_PATH="${WORK}/cache" ENROOT_DATA_PATH="${WORK}/data" ENROOT_TEMP_PATH="${WORK}/tmp"
export ENROOT_RUNTIME_PATH="${WORK}/run"
mkdir -p "${ENROOT_CACHE_PATH}" "${ENROOT_DATA_PATH}" "${ENROOT_TEMP_PATH}" "${ENROOT_RUNTIME_PATH}"
cleanup() {
  enroot remove -f "${NAME}" < /dev/null > /dev/null 2>&1 || true
  rm -rf "${WORK}"
}
trap cleanup EXIT

# enroot reads ":<tag>" into the manifest URL as it is, so a digest works as the tag. stdin is closed: on an
# authentication failure enroot asks for a password, and would read this script's input.
enroot import -o "${WORK}/base.sqsh" "docker://debian:sha256:${DIGEST}" < /dev/null
enroot create -n "${NAME}" "${WORK}/base.sqsh" < /dev/null

# apt drops to its _apt user for downloads, which this one-uid namespace does not have.
enroot start --root --rw \
  -e "NODE_VERSION=${NODE_VERSION}" -e "CLAUDE_CODE_VERSION=${CLAUDE_CODE_VERSION}" \
  -e "NODE_SUM_X64=${NODE_SUM_X64}" -e "NODE_SUM_ARM64=${NODE_SUM_ARM64}" \
  "${NAME}" bash -s << 'BUILD'
set -euo pipefail
apt() { apt-get -o APT::Sandbox::User=root "$@"; }
apt update -qq
apt install -y -qq --no-install-recommends ca-certificates curl git procps xz-utils socat iproute2 > /dev/null
rm -rf /var/lib/apt/lists/*
case "$(dpkg --print-architecture)" in
  amd64) arch=x64; sum="${NODE_SUM_X64}" ;;
  arm64) arch=arm64; sum="${NODE_SUM_ARM64}" ;;
  *) echo "no Node build pinned for $(dpkg --print-architecture)" >&2; exit 1 ;;
esac
curl -fsSLo /tmp/node.tar.xz "https://nodejs.org/dist/v${NODE_VERSION}/node-v${NODE_VERSION}-linux-${arch}.tar.xz"
echo "${sum}  /tmp/node.tar.xz" | sha256sum -c -
mkdir -p /opt/node22
tar -xJf /tmp/node.tar.xz -C /opt/node22 --strip-components=1 --no-same-owner
rm /tmp/node.tar.xz
ln -sf /opt/node22/bin/node /usr/local/bin/node
ln -sf /opt/node22/bin/npm /usr/local/bin/npm
npm install -g --prefix=/usr/local --no-audit --no-fund "@anthropic-ai/claude-code@${CLAUDE_CODE_VERSION}"
npm cache clean --force
/usr/local/bin/claude --version
grep -q '^agent:' /etc/passwd || echo 'agent:x:0:0:agent:/home/agent:/bin/bash' >> /etc/passwd
grep -q '^agent:' /etc/group || echo 'agent:x:0:' >> /etc/group
grep -q '^honing-agent:' /etc/passwd || echo 'honing-agent:x:1000:1000:agent:/home/agent:/bin/bash' >> /etc/passwd
grep -q '^honing-agent:' /etc/group || echo 'honing-agent:x:1000:' >> /etc/group
# The sandbox's mount points, so its read-only root need not create them.
mkdir -p /home/agent /workspace /run/honing /run/honing-egress
BUILD

mkdir -p "$(dirname "${OUT}")"
enroot export -f -o "${OUT}" "${NAME}" < /dev/null
echo "Claude Code ${CLAUDE_CODE_VERSION} on Node ${NODE_VERSION} (debian@sha256:${DIGEST}) in ${OUT}"
