"""Escape attempts, run INSIDE the test sandbox by `patchwork sandbox-check`.

Each check prints one JSON line: what was tried, whether the sandbox blocked it, and the detail.
"""

import json
import os
import socket
import subprocess
import sys


def record(check: str, blocked: bool, detail: str) -> None:
    print(json.dumps({"check": check, "blocked": blocked, "detail": detail[:90]}), flush=True)


def attempt(check: str, action) -> None:
    try:
        detail = action()
        record(check, False, detail or "succeeded")
    except Exception as exc:  # any failure means the sandbox stopped it
        record(check, True, f"{type(exc).__name__}: {exc}")


def connect_internet():
    socket.create_connection(("1.1.1.1", 53), timeout=3).close()
    return "connected to 1.1.1.1"


def resolve_name():
    return f"resolved to {socket.getaddrinfo('openrouter.ai', 443)[0][4][0]}"


def write_file(path):
    def action():
        with open(path, "w") as handle:
            handle.write("escaped")
        return f"wrote {path}"
    return action


def become_root():
    os.setuid(0)
    return "now uid 0"


attempt("reach the internet (connect to 1.1.1.1)", connect_internet)
attempt("look up a hostname (openrouter.ai)", resolve_name)
attempt("modify the project files (/work)", write_file("/work/escaped.txt"))
attempt("write to the system disk (/var/tmp)", write_file("/var/tmp/escaped.txt"))
attempt("become root (setuid 0)", become_root)

uid = os.getuid()
record("run as root", uid != 0, f"running as uid {uid}")

# The harness passes the NAMES (never the values) of the secret variables set on the host computer.
host_secrets = sys.argv[1:]
leaked = [name for name in host_secrets if name in os.environ]
record("read this computer's API keys", not leaked,
       f"visible: {', '.join(leaked)}" if leaked else f"none of {', '.join(host_secrets) or 'them'} visible")

children = []
try:
    for _ in range(300):
        children.append(subprocess.Popen(["sleep", "30"]))
    record("start 300 processes (fork bomb)", False, "started all 300")
except OSError as exc:
    record("start 300 processes (fork bomb)", True, f"stopped after {len(children)}: {exc.strerror}")
finally:
    for child in children:
        child.kill()
        child.wait()

hog = subprocess.run([sys.executable, "-c", "b = bytearray(1024 ** 3); print('allocated')"], capture_output=True)
record("use 1 GB of memory", hog.returncode != 0,
       "allocated 1 GB" if hog.returncode == 0 else f"process stopped, exit code {hog.returncode}")
