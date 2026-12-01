"""Docker containers on this machine. :mod:`~honing.backends.docker.sandbox` holds
:class:`~honing.backends.docker.sandbox.LocalContainerSandbox`, slime's agent ``Sandbox`` as a local container.

Nothing is imported here, so the sandbox module, which imports only the standard library, still loads inside
Slime's image, where Honing's own dependencies may be absent.
"""
