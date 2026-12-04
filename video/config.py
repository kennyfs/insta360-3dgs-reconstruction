# config.py: where the video tools find things. Every path can be changed with an environment variable.
import os
VIDEO = os.path.dirname(os.path.abspath(__file__)); REPO = os.path.dirname(VIDEO)
DATA = os.environ.get("VIDEO_DATA", os.path.join(REPO, "scratch", "video"))  # the documents (keys.json, board.json, photos): not in git
WORK = os.environ.get("VIDEO_WORK", "/sec/toyo_video")                        # renders, previews and the served site: large
SITE = os.path.join(WORK, "site")                                             # built by setup_site.py, served by edsrv.py
SCENES = os.path.join(SITE, "scenes.json")                                    # every scene the tools know (scenes_all.py)
TOYO_VIEW = os.environ.get("TOYO_VIEW", "/sec/toyo_view_c2")                  # Toyosato viewer build: lib/, scenes/, scenes.json
KAIGAKE_VIEW = os.environ.get("KAIGAKE_VIEW", os.path.expanduser("~/kaigake_view"))  # Kaigake viewer build
HTTP_PORT = int(os.environ.get("VIDEO_HTTP_PORT", "8085"))                    # edsrv.py
CDP_PORT = os.environ.get("VIDEO_CDP_PORT", "9333")                           # the headless Chrome that renders
URL = f"http://127.0.0.1:{HTTP_PORT}"
CDP = ["node", os.path.join(REPO, "viewer", "tools", "cdp.mjs"), CDP_PORT]
