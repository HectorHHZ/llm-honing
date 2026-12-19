# Claude Code agent image

The image `SlimeEpisodeRunner` (`honing/backends/slime/agent_runner.py`) runs Claude Code episodes in. It has the
sandbox's tools, Node 22.23.3, Claude Code 2.1.302 at `/usr/local/bin/claude`, and the `agent` user.

```bash
docker build -t honing-claude-code integrations/claude-code
```

The sandbox cannot install the CLI per episode: its root filesystem is read-only, and on its restricted network it
reaches only the model adapter, not npm's registry, which serves the CLI's per-platform binary. So the CLI and the
user are built in. Add what your tasks need on top, and set `AgentEpisodeSettings.image` to the result. The egress
proxy's image is built separately:

```bash
docker build -t honing-egress -f honing/backends/docker/egress.Dockerfile honing/backends/docker
```

To change the CLI's version, change `CLAUDE_CODE_VERSION` in the Dockerfile and the version
`tests/test_docker_egress.py` and `tests/test_slime_agent_worker.py` expect.

## Without Docker: enroot

On a machine with enroot and no Docker daemon (Orchard's nodes), build the same image as a squashfs file and run
episodes with `AgentEpisodeSettings(runtime="enroot", image="<path>.sqsh")`:

```bash
scripts/enroot/build-claude-code.sh /tmp/honing-claude-code.sqsh
```

The script reads the Debian digest, the Node and Claude Code versions and Node's checksums from the Dockerfile, so
the two images cannot drift. It adds socat and iproute2 (the sandbox's egress forwarder and loopback), gives the
`agent` user and group uid 0 (an enroot sandbox maps one uid, as root, so that is the only owner slime's `chown` can
set), and names uid 1000 `honing-agent`: the agent's commands run as uid 1000 in a user namespace of their own, so the
agent is not root. The image is about 1 GB unpacked: build it on
node-local disk (`ENROOT_BUILD_DIR`, default `/tmp`).
