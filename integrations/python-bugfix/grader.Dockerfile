# The image the python-bugfix suite is graded in under DockerGrading (honing/backends/docker/grading.py): python3
# for grade.py, and setpriv (util-linux), tar and sh, which the base already has. The base is pinned by its
# multi-arch digest, as honing/backends/docker/sandbox.Dockerfile's is.
FROM debian:bookworm-slim@sha256:7c7b2c966bc9ee8cedfeef67e0e279108992c77681fa595db4a9d65c06ccc587

RUN apt-get update \
    && apt-get install -y --no-install-recommends python3 \
    && rm -rf /var/lib/apt/lists/*
