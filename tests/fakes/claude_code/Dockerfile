# The sandbox image (honing/backends/docker/sandbox.Dockerfile) plus python3, which the fake Claude Code CLI
# next to this file runs on, and which the example tasks' code needs. BASE is that image's tag.
#
# Like integrations/claude-code/Dockerfile, the CLI and the agent user are in the image: the agent sandbox's root
# filesystem is read-only, so neither can be added at episode time.
ARG BASE
FROM ${BASE}

COPY claude /usr/local/bin/claude
RUN apt-get update \
    && apt-get install -y --no-install-recommends python3 \
    && rm -rf /var/lib/apt/lists/* \
    && chmod 0755 /usr/local/bin/claude \
    && useradd -m -s /bin/bash agent
