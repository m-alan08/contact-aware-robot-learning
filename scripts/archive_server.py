"""Receive run archives from other pods onto the network volume: PUT /<token>/<name> (e.g. curl -T a.tgz URL).

  python archive_server.py TOKEN /workspace/archive     (on a pod that mounts the volume and exposes 8000/http)
Refuses unknown tokens, nested names, dotfiles and existing files.
"""
import http.server, os, sys

TOKEN, ROOT = sys.argv[1], sys.argv[2]


class H(http.server.BaseHTTPRequestHandler):
    def do_PUT(self):
        parts = self.path.strip("/").split("/")
        if len(parts) != 2 or parts[0] != TOKEN or parts[1].startswith(".") or not parts[1]:
            return self.reply(403)
        dst = os.path.join(ROOT, parts[1])
        if os.path.exists(dst):
            return self.reply(409)
        n = int(self.headers["Content-Length"])
        with open(dst + ".part", "wb") as f:
            while n:
                b = self.rfile.read(min(n, 1 << 20))
                f.write(b)
                n -= len(b)
        os.rename(dst + ".part", dst)
        self.reply(201)

    def reply(self, code):
        self.send_response(code)
        self.end_headers()


os.makedirs(ROOT, exist_ok=True)
http.server.ThreadingHTTPServer(("0.0.0.0", 8000), H).serve_forever()
