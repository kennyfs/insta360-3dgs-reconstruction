# edsrv.py: the static server for the previews and editor.html (serves config.SITE on 127.0.0.1:config.HTTP_PORT), plus PUT
# for the editor's two files, so a save in the browser lands where board/render scripts read it. Only these names can be
# written (and images under media/, for the end photo), and every keys.json save also keeps a copy in keys_hist/ so no edit is lost to a bad save.
#   python3 edsrv.py [PORT] [HOST]: HOST other than 127.0.0.1 (e.g. 0.0.0.0, to watch the preview on a phone on the home
#   network) serves read-only: PUT is refused, so nobody else on the network can overwrite the files.
import http.server, os, re, sys, time
import config
from functools import partial

HERE = config.DATA  # saves land in the documents folder
SITE = config.SITE
WRITABLE = {"/keys.json": "keys.json", "/board.json": "board.json",  # editor.html; ?doc=kaigake edits kaigake_keys.json / kaigake_board.json
            "/kaigake_keys.json": "kaigake_keys.json", "/kaigake_board.json": "kaigake_board.json"}

class H(http.server.SimpleHTTPRequestHandler):
    def end_headers(self):
        self.send_header("Cache-Control", "no-cache")  # scene files are large but revalidate cheaply; edits must show at once
        super().end_headers()
    def do_PUT(self):
        path = self.path.split("?")[0]
        name = WRITABLE.get(path) or (path[1:] if re.fullmatch(r"/media/[a-z0-9._-]+\.(jpe?g|png|webp)", path) else None)  # the end photo, uploaded by the editor
        if HOST != "127.0.0.1": name = None
        if not name: self.send_error(403); return
        data = self.rfile.read(int(self.headers["Content-Length"]))
        os.makedirs(os.path.dirname(os.path.join(HERE, name)), exist_ok=True)
        with open(os.path.join(HERE, name), "wb") as f: f.write(data)
        if name.endswith("keys.json"):
            os.makedirs(os.path.join(HERE, "keys_hist"), exist_ok=True)
            with open(os.path.join(HERE, "keys_hist", time.strftime(name[:-5] + "_%m%d_%H%M%S.json")), "wb") as f: f.write(data)
        self.send_response(204); self.end_headers()
    def log_message(self, *a): pass

HOST = sys.argv[2] if len(sys.argv) > 2 else "127.0.0.1"
http.server.ThreadingHTTPServer((HOST, int(sys.argv[1]) if len(sys.argv) > 1 else config.HTTP_PORT), partial(H, directory=SITE)).serve_forever()
