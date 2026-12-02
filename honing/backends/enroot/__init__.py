"""Enroot containers on this machine, for clusters without a Docker daemon.

:mod:`~honing.backends.enroot.sandbox` holds :class:`~honing.backends.enroot.sandbox.EnrootSandbox`,
slime's agent ``Sandbox`` as an unprivileged enroot container. Nothing is imported here, so the
sandbox module, which imports only the standard library and the Docker sandbox's helpers, still
loads inside Slime's environment.
"""
