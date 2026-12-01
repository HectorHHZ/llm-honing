# The agent image for Claude Code episodes on slime (honing/backends/slime/agent_runner.py): the sandbox's tools
# (honing/backends/docker/sandbox.Dockerfile), Node 22, the Claude Code CLI at /usr/local/bin/claude, and the agent
# user. The CLI is installed here because the sandbox cannot: its root filesystem is read-only and its network
# reaches only the model adapter, not npm's registry, which serves the CLI's per-platform binary.
#
# Node is checked against nodejs.org's SHASUMS256 for v22.23.3. npm checks the CLI's tarball and its platform
# package against the registry's integrity hashes for the pinned version. Built locally; not pushed to a registry.
#
#   docker build -t honing-claude-code integrations/claude-code
FROM debian:bookworm-slim@sha256:7c7b2c966bc9ee8cedfeef67e0e279108992c77681fa595db4a9d65c06ccc587

ARG NODE_VERSION=22.23.3
ARG CLAUDE_CODE_VERSION=2.1.302

RUN apt-get update \
    && apt-get install -y --no-install-recommends ca-certificates curl git procps xz-utils \
    && rm -rf /var/lib/apt/lists/*

# The architecture from dpkg, not BuildKit's TARGETARCH, so the classic builder (colima's default) builds it too.
RUN set -eu; \
    case "$(dpkg --print-architecture)" in \
        arm64) arch=arm64; sum=a44aeb94849a299b22df10b9e622ec2f605c2183501bc40590705131de7c740f ;; \
        amd64) arch=x64; sum=df450af89261115ef9f9e3830c3eeb2cc9213b63c720b1af623cb5dcbe2e02de ;; \
        *) echo "no Node build pinned for $(dpkg --print-architecture)" >&2; exit 1 ;; \
    esac; \
    curl -fsSLo /tmp/node.tar.xz "https://nodejs.org/dist/v${NODE_VERSION}/node-v${NODE_VERSION}-linux-${arch}.tar.xz"; \
    echo "${sum}  /tmp/node.tar.xz" | sha256sum -c -; \
    mkdir -p /opt/node22; \
    tar -xJf /tmp/node.tar.xz -C /opt/node22 --strip-components=1; \
    rm /tmp/node.tar.xz; \
    ln -s /opt/node22/bin/node /usr/local/bin/node; \
    ln -s /opt/node22/bin/npm /usr/local/bin/npm

RUN npm install -g --prefix=/usr/local --no-audit --no-fund "@anthropic-ai/claude-code@${CLAUDE_CODE_VERSION}" \
    && npm cache clean --force \
    && /usr/local/bin/claude --version \
    && useradd -m -s /bin/bash agent

# The CLI must not try to update itself: the sandbox could not reach the registry anyway.
ENV DISABLE_AUTOUPDATER=1
