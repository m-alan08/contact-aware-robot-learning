"""Receive run archives from other pods onto the network volume.

  python archive_server.py TOKEN /workspace/archive 8000    (on a pod that mounts the volume and exposes 8000/http)
  PUT /<token>/<name>   store a file (201 + its sha256; 409 if it exists; 423 if an upload of it is in progress;
                        400 if the body ended early)
  GET /<token>/<name>   the sha256 the server computed while receiving it (404 if not stored)
Refuses unknown tokens, nested names and dotfiles.
"""
import hashlib, http.server, os, sys

TOKEN, ROOT, PORT = sys.argv[1], sys.argv[2], int(sys.argv[3])


class H(http.server.BaseHTTPRequestHandler):
    def target(self):
        p = self.path.strip("/").split("/")
        ok = len(p) == 2 and p[0] == TOKEN and p[1] != "" and not p[1].startswith(".")
        return os.path.join(ROOT, p[1]) if ok else None

    def refuse(self, code):  # read the body first: replying early breaks the client's pipe and hides the code from curl
        n = int(self.headers["Content-Length"])
        while n:
            b = self.rfile.read(min(n, 1 << 20))
            if not b:
                break
            n -= len(b)
        self.reply(code)

    def do_PUT(self):
        dst = self.target()
        if dst is None:
            return self.refuse(403)
        if os.path.exists(dst):
            return self.refuse(409)
        try:
            fd = os.open(dst + ".part", os.O_WRONLY | os.O_CREAT | os.O_EXCL)
        except FileExistsError:
            return self.refuse(423)
        n, h = int(self.headers["Content-Length"]), hashlib.sha256()
        with os.fdopen(fd, "wb") as f:
            while n:
                b = self.rfile.read(min(n, 1 << 20))
                if not b:
                    break
                f.write(b)
                h.update(b)
                n -= len(b)
        if n:
            os.remove(dst + ".part")
            return self.reply(400)
        os.rename(dst + ".part", dst)
        with open(dst + ".sha256", "w") as f:
            f.write(h.hexdigest())
        self.reply(201, h.hexdigest())

    def do_GET(self):
        dst = self.target()
        if dst is None or not os.path.exists(dst + ".sha256"):
            return self.reply(404)
        self.reply(200, open(dst + ".sha256").read())

    def reply(self, code, body=""):
        self.send_response(code)
        self.end_headers()
        self.wfile.write(body.encode())


os.makedirs(ROOT, exist_ok=True)
http.server.ThreadingHTTPServer(("0.0.0.0", PORT), H).serve_forever()
