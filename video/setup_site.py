# setup_site.py: (re)build the site edsrv.py serves (config.SITE): links to these tools, to the viewer's modules, to the
# viewer builds' lib/ and scenes, and to the documents in config.DATA. Also links video/lib (three.js for frame.mjs in
# Node). Run once after a checkout, or after moving anything; it also writes the scene list (scenes_all.py).
import os, subprocess, sys
import config as C
os.makedirs(C.SITE, exist_ok=True); os.makedirs(C.DATA, exist_ok=True)
for f in os.listdir(C.SITE):  # the site holds only links
    p = os.path.join(C.SITE, f)
    if os.path.islink(p): os.remove(p)
links = {f: os.path.join(C.VIDEO, f) for f in ["editor.html", "claude_v1.html", "render.html", "overlay.html", "film.mjs", "frame.mjs"]}
links |= {f: os.path.join(C.REPO, "viewer", f) for f in ["index.html", "align.js", "collide.js", "fly.js", "frames.js", "i18n.js", "joystick.js", "perf.js", "voxel.js"]}
links |= {"lib": os.path.join(C.TOYO_VIEW, "lib"), "scenes": os.path.join(C.TOYO_VIEW, "scenes"), "kscenes": os.path.join(C.KAIGAKE_VIEW, "scenes"),
          "scenes.json": os.path.join(C.DATA, "scenes_all.json")}
links |= {f: os.path.join(C.DATA, f) for f in ["keys.json", "board.json", "claude_v1.json", "claude_v1_keys.json", "kaigake_keys.json",
                                               "kaigake_board.json", "end_photo.jpg", "media"]}
os.makedirs(os.path.join(C.DATA, "media"), exist_ok=True)
for name, target in links.items(): os.symlink(target, os.path.join(C.SITE, name))
lib = os.path.join(C.VIDEO, "lib")
if os.path.islink(lib): os.remove(lib)
os.symlink(os.path.join(C.TOYO_VIEW, "lib"), lib)
subprocess.run([sys.executable, os.path.join(C.VIDEO, "scenes_all.py")], check=True)
missing = [n for n, t in links.items() if not os.path.exists(t)]
print(f"{C.SITE}: {len(links)} links" + (f"; not there yet: {', '.join(missing)}" if missing else ""))
