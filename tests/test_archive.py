"""archive_server.py contract: store with server-side sha256, refuse duplicates, concurrent and truncated uploads."""
import hashlib, http.client, socket, subprocess, sys, time
from pathlib import Path

SERVER = Path(__file__).resolve().parents[1] / "scripts" / "archive_server.py"


def put(port, path, body, length):
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
    c.putrequest("PUT", path)
    c.putheader("Content-Length", str(length))
    c.endheaders()
    c.send(body)
    if length > len(body):            # body ends early: close the write side so the server sees EOF
        c.sock.shutdown(socket.SHUT_WR)
    r = c.getresponse()
    return r.status, r.read().decode()


def get(port, path):
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
    c.request("GET", path)
    r = c.getresponse()
    return r.status, r.read().decode()


def test_archive_server_contract(tmp_path):
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    p = subprocess.Popen([sys.executable, str(SERVER), "tok", str(tmp_path), str(port)])
    try:
        for _ in range(50):
            try:
                socket.create_connection(("127.0.0.1", port), timeout=0.2).close()
                break
            except OSError:
                time.sleep(0.1)
        data = b"x" * 3_000_000
        want = hashlib.sha256(data).hexdigest()
        assert put(port, "/tok/a.tgz", data, len(data)) == (201, want)
        assert get(port, "/tok/a.tgz") == (200, want) and (tmp_path / "a.tgz").read_bytes() == data
        assert put(port, "/tok/a.tgz", data, len(data))[0] == 409
        assert put(port, "/bad/b.tgz", data, len(data))[0] == 403
        (tmp_path / "c.tgz.part").write_bytes(b"in progress")
        assert put(port, "/tok/c.tgz", data, len(data))[0] == 423
        assert put(port, "/tok/d.tgz", data[:1000], len(data))[0] == 400
        assert not (tmp_path / "d.tgz").exists() and not (tmp_path / "d.tgz.part").exists()
        assert get(port, "/tok/d.tgz")[0] == 404
    finally:
        p.terminate()
