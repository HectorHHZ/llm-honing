# The egress proxy for an agent sandbox on a restricted network (honing/backends/docker/egress.py): socat, which
# forwards one port to one address on the host, and nothing else. It runs as nobody. The base is the sandbox image's
# Debian, pinned by its multi-arch digest, so the same file builds on arm64 and amd64.
FROM debian:bookworm-slim@sha256:7c7b2c966bc9ee8cedfeef67e0e279108992c77681fa595db4a9d65c06ccc587

RUN apt-get update \
    && apt-get install -y --no-install-recommends socat \
    && rm -rf /var/lib/apt/lists/*

USER 65534:65534
