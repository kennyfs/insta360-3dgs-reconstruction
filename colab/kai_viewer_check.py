# Viewer check on the Colab VM (no rendering on the workstations): serve SITE_DIR, open the viewer in headless Chromium
# (GPU via ANGLE/Vulkan if available, else SwiftShader on the VM's CPU), screenshot the start view and a few capture-route
# jumps (key "]"), print console errors and the viewer's stat line. Usage: python kai_viewer_check.py SITE_DIR OUT_DIR [QUERY]
import http.server, functools, os, sys, threading, time
from playwright.sync_api import sync_playwright
site, out = sys.argv[1], sys.argv[2]; q = sys.argv[3] if len(sys.argv) > 3 else ""; os.makedirs(out, exist_ok=True)
srv = http.server.ThreadingHTTPServer(("127.0.0.1", 8765), functools.partial(http.server.SimpleHTTPRequestHandler, directory=site))
threading.Thread(target=srv.serve_forever, daemon=True).start()
gpu = ["--ignore-gpu-blocklist", "--enable-gpu", "--use-angle=vulkan", "--enable-features=Vulkan", "--enable-unsafe-webgpu"]
cpu = ["--use-angle=swiftshader", "--enable-unsafe-swiftshader", "--ignore-gpu-blocklist"]
with sync_playwright() as pw:
    for name, args in (("gpu", gpu), ("cpu", cpu)):
        b = pw.chromium.launch(headless=True, args=["--no-sandbox"] + args)
        p = b.new_page(viewport={"width": 1280, "height": 720}); errs = []
        p.on("console", lambda m: errs.append(f"[{m.type}] {m.text[:200]}") if m.type in ("error", "warning") else None)
        p.on("pageerror", lambda e: errs.append(f"[pageerror] {str(e)[:200]}"))
        p.goto(f"http://127.0.0.1:8765/index.html?{q}", wait_until="load")
        renderer = p.evaluate("(() => { const c = document.createElement('canvas').getContext('webgl2'); const d = c && c.getExtension('WEBGL_debug_renderer_info'); return d ? c.getParameter(d.UNMASKED_RENDERER_WEBGL) : String(!!c); })()")
        print(name, "renderer:", renderer, flush=True)
        if name == "gpu" and ("SwiftShader" in renderer or renderer in ("false", "")): b.close(); continue
        t0 = time.time()
        while time.time() - t0 < 240 and not p.evaluate("document.getElementById('load')?.classList.contains('hidden')"): time.sleep(2)
        time.sleep(15); print("loaded in", round(time.time() - t0), "s; stat:", p.evaluate("document.getElementById('stat')?.textContent"), flush=True)
        p.keyboard.press("h"); time.sleep(1)
        for i in range(6):
            p.screenshot(path=f"{out}/view_{i}.png", timeout=180000); print("shot", i, flush=True)
            for _ in range(4): p.keyboard.press("BracketRight"); time.sleep(0.5)
            time.sleep(8)
        print("\n".join(errs[:20]) or "no console errors"); b.close(); break
