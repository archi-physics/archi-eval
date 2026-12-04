# Runs INSIDE the per-try sandbox (sandbox.py) with the system Python (3.9 or later, standard library only): it must
# not import anything from the harness.
"""The first process inside a try's sandbox: open the try's loopback ports, then run the agent.

    python3 sandbox_launch.py PORT=SOCKET [PORT=SOCKET ...] -- PROGRAM [ARGS ...]

The sandbox has its own network namespace with nothing in it but loopback. Each PORT=SOCKET pair listens on
127.0.0.1:PORT and relays every connection, byte for byte, to the unix socket SOCKET, which the harness serves
outside the sandbox (an MCP tool proxy or the model egress proxy). Those sockets are the try's only routes out.

The listeners are open before PROGRAM starts. PROGRAM inherits stdin, stdout and stderr; SIGINT and SIGTERM are
passed on to it; this process exits with PROGRAM's exit code (128 + signal number when a signal ended it).
"""
import signal
import socket
import subprocess
import sys
import threading


def _pipe(src, dst):
    try:
        while True:
            data = src.recv(65536)
            if not data:
                break
            dst.sendall(data)
    except OSError:
        pass
    finally:
        for s in (src, dst):
            try:
                s.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass


def _serve(listener, path):
    while True:
        try:
            client, _addr = listener.accept()
        except OSError:
            return
        upstream = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        try:
            upstream.connect(path)
        except OSError:
            client.close()
            upstream.close()
            continue
        threading.Thread(target=_pipe, args=(client, upstream), daemon=True).start()
        threading.Thread(target=_pipe, args=(upstream, client), daemon=True).start()


def main(argv):
    if "--" not in argv:
        sys.exit("usage: sandbox_launch.py PORT=SOCKET ... -- PROGRAM [ARGS ...]")
    cut = argv.index("--")
    specs, program = argv[:cut], argv[cut + 1:]
    if not program:
        sys.exit("sandbox_launch.py: no program to run")
    for spec in specs:
        port, _, path = spec.partition("=")
        listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        listener.bind(("127.0.0.1", int(port)))
        listener.listen(64)
        threading.Thread(target=_serve, args=(listener, path), daemon=True).start()
    child = subprocess.Popen(program)
    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, lambda s, _f: child.send_signal(s))
    code = child.wait()
    sys.exit(128 - code if code < 0 else code)


if __name__ == "__main__":
    main(sys.argv[1:])
