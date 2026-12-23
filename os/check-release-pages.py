#!/usr/bin/env python3
"""Answers as GitHub's release pages of a repository do, for the checks of an update from them
(os/check-pkgs.sh releases), from a directory: each directory in it is a release named by its tag,
whose files are the release's, and the file `latest`, where there is one, holds the tag of the
newest weekly.

    check-release-pages.py DIR PORT

Of a repository's /releases it answers what an update asks for: /latest redirects to the newest
weekly's page, /latest/download/FILE to that release's file, /download/TAG/FILE redirects to where
the file is, as GitHub's does to another host, and /releases.atom lists the releases, the last
changed first. Everything else is 404. It listens on this host alone, reads DIR anew for each
request, and prints each request's path and status.
"""

import http.server
import os
import re
import sys

root, port = sys.argv[1], int(sys.argv[2])
BASE = "/releases"


class Pages(http.server.SimpleHTTPRequestHandler):
    def __init__(self, *args):
        super().__init__(*args, directory=root)

    def log_message(self, format, *args):
        print(self.path, args[1] if len(args) > 1 else "", flush=True)

    def send_to(self, where):
        self.send_response(302)
        self.send_header("Location", where)
        self.send_header("Content-Length", "0")
        self.end_headers()

    def do_GET(self):
        self.answer(super().do_GET)

    def do_HEAD(self):
        self.answer(super().do_HEAD)

    def answer(self, send_file):
        here = f"http://127.0.0.1:{port}"
        try:
            with open(os.path.join(root, "latest"), encoding="ascii") as f:
                latest = f.read().strip()
        except FileNotFoundError:
            latest = None
        if self.path == f"{BASE}.atom":
            tags = [e for e in os.scandir(root) if e.is_dir()]
            tags.sort(key=lambda e: e.stat().st_mtime, reverse=True)
            feed = "".join(f'<link href="{here}{BASE}/tag/{t.name}"/>\n' for t in tags).encode()
            self.send_response(200)
            self.send_header("Content-Length", str(len(feed)))
            self.end_headers()
            if self.command == "GET":
                self.wfile.write(feed)
        elif self.path == f"{BASE}/latest" and latest:
            self.send_to(f"{here}{BASE}/tag/{latest}")
        elif (m := re.fullmatch(rf"{BASE}/latest/download/([^/]+)", self.path)) and latest:
            self.send_to(f"{here}{BASE}/download/{latest}/{m[1]}")
        elif (m := re.fullmatch(rf"{BASE}/download/([^/]+/[^/]+)", self.path)) and os.path.isfile(
            os.path.join(root, m[1])
        ):
            self.send_to(f"{here}/file/{m[1]}")
        elif self.path.startswith("/file/"):
            self.path = self.path[len("/file") :]
            send_file()
        else:
            self.send_error(404)


http.server.ThreadingHTTPServer(("127.0.0.1", port), Pages).serve_forever()
