#!/usr/bin/env python3
# Runs INSIDE the per-try sandbox (sandbox.py) as the `okg` command, with the system Python (3.9 or later,
# standard library only): it must not import the harness.
"""okg, as this session offers it: the read commands search, inspect, expand, filter, aggregate and map, and
`okg guide` when the okg build serves it.

This program holds no okg code. It hands its argument list, unchanged, to the session's runner outside the sandbox
over the session's own unix socket; the runner runs the real okg command-line program and sends back its standard
output, its standard error and its exit code, which this program repeats. Exit codes of its own: 124 when the
runner stopped the command at its time limit, 125 when the runner could not be reached or could not run the
command, 126 when the runner refused the command (the reason is on standard error).
"""
import base64
import json
import os
import socket
import sys

CONFIG = os.environ.get("OKG_CLI_CONFIG", "")
EXIT_UNREACHABLE = 125
#: The longest reply read: both output streams at the runner's cap, base64, plus the envelope.
MAX_REPLY_BYTES = 64 << 20


def _die(msg):
    sys.stderr.write("okg: " + msg + "\n")
    sys.exit(EXIT_UNREACHABLE)


def main(argv):
    try:
        with open(CONFIG) as f:
            cfg = json.load(f)
        path, token, wait_s = cfg["socket"], cfg["token"], float(cfg["wait_s"])
    except (OSError, ValueError, KeyError, TypeError):
        _die("no session configuration (OKG_CLI_CONFIG)")
    try:
        request = json.dumps({"token": token, "argv": argv}).encode("utf-8") + b"\n"
    except (UnicodeEncodeError, ValueError):
        _die("an argument is not valid text")
    s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    s.settimeout(wait_s)
    try:
        s.connect(path)
        s.sendall(request)
        chunks, n = [], 0
        while True:
            data = s.recv(1 << 16)
            if not data:
                break
            n += len(data)
            if n > MAX_REPLY_BYTES:
                _die("the runner's reply is too long")
            chunks.append(data)
    except socket.timeout:
        _die("no reply from the runner in %g s" % wait_s)
    except OSError as e:
        _die("cannot reach the runner: %s" % e)
    finally:
        s.close()
    try:
        reply = json.loads(b"".join(chunks).decode("utf-8"))
        out, err, rc = base64.b64decode(reply["stdout"]), base64.b64decode(reply["stderr"]), int(reply["rc"])
    except (ValueError, KeyError, TypeError):
        _die("the runner sent no usable reply")
    for stream, data in ((sys.stdout, out), (sys.stderr, err)):
        try:
            stream.buffer.write(data)
            stream.flush()
        except (OSError, ValueError):  # a closed pipe (`okg ... | head`): the exit code still stands
            pass
    return rc


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
