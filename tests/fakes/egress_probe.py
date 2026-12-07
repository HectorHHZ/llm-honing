"""Runs inside a sandbox with python3: which connections and name lookups work from there.

``python3 egress_probe.py SPEC`` prints one JSON object. ``SPEC`` is a JSON object:

``tcp``
    ``{name: [host, port]}``: ``open``, ``refused`` (a host answered with a reset), ``unreachable``
    (no route), ``timeout``, ``no-answer`` (the name lookup got no answer, ``EAI_AGAIN``),
    ``no-such-name`` (a resolver answered that the name does not exist), or another error's name.
``udp``
    ``{name: [host, port]}``: ``sent`` once a datagram left, else the error as for ``tcp``.
``http``
    ``{name: url}``: ``"<status> <first 40 bytes of the body>"``, or the error as for ``tcp``. Environment
    variables in the URL (``$NAME``) are expanded.
``dns``
    ``[name, ...]``: the addresses each resolves to, or ``no-answer`` / ``no-such-name`` / another error.

It also reports ``routes``, the destinations in ``/proc/net/route`` with their gateways, and
``ipv6``, the interfaces that have an IPv6 address.
"""

import errno
import json
import os
import socket
import sys
import urllib.error
import urllib.request

TIMEOUT_SECONDS = 3


def failure(error):
    if isinstance(error, socket.gaierror):
        return {socket.EAI_AGAIN: "no-answer", socket.EAI_NONAME: "no-such-name"}.get(
            error.errno, f"gai-{error.errno}"
        )
    if isinstance(error, urllib.error.URLError) and isinstance(error.reason, OSError):
        return failure(error.reason)
    if isinstance(error, (socket.timeout, TimeoutError)):
        return "timeout"
    if isinstance(error, OSError) and error.errno is not None:
        names = {errno.ECONNREFUSED: "refused", errno.ENETUNREACH: "unreachable", errno.EHOSTUNREACH: "unreachable"}
        return names.get(error.errno, errno.errorcode.get(error.errno, str(error.errno)))
    return type(error).__name__


def tcp(host, port):
    try:
        socket.create_connection((host, port), TIMEOUT_SECONDS).close()
    except Exception as error:
        return failure(error)
    return "open"


def udp(host, port):
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
            sock.sendto(b"\0" * 12, (host, port))
    except Exception as error:
        return failure(error)
    return "sent"


def http(url):
    try:
        with urllib.request.urlopen(os.path.expandvars(url), timeout=TIMEOUT_SECONDS) as response:
            return f"{response.status} {response.read(40).decode(errors='replace')}"
    except urllib.error.HTTPError as error:
        return f"{error.code}"
    except Exception as error:
        return failure(error)


def lookup(name):
    try:
        return sorted({info[4][0] for info in socket.getaddrinfo(name, 80)})
    except Exception as error:
        return failure(error)


def main(spec):
    with open("/proc/net/route", encoding="ascii") as handle:
        rows = [line.split() for line in handle.read().splitlines()[1:]]
    with open("/proc/net/if_inet6", encoding="ascii") as handle:
        ipv6 = sorted({line.split()[-1] for line in handle.read().splitlines()})
    return {
        "tcp": {name: tcp(*target) for name, target in spec.get("tcp", {}).items()},
        "udp": {name: udp(*target) for name, target in spec.get("udp", {}).items()},
        "http": {name: http(url) for name, url in spec.get("http", {}).items()},
        "dns": {name: lookup(name) for name in spec.get("dns", [])},
        "routes": [{"interface": row[0], "destination": row[1], "gateway": row[2]} for row in rows],
        "ipv6": ipv6,
    }


if __name__ == "__main__":
    print(json.dumps(main(json.loads(sys.argv[1]))))
