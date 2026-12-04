# scenes_all.py: the scene list the video tools serve (site/scenes.json): Toyosato's scenes plus the Kaigake school
# (kaigake_s4, from config.KAIGAKE_VIEW; its files are served under kscenes/), so the editor, previews and make_video.py
# work for both. Writes DATA/scenes_all.json (setup_site.py runs this).
import json, os
import config as C
toyo = json.load(open(os.path.join(C.TOYO_VIEW, "scenes.json")))
kf = os.path.join(C.KAIGAKE_VIEW, "scenes.json")
kai = [m for m in json.load(open(kf)) if m["id"] == "kaigake_s4"] if os.path.exists(kf) else []
for m in kai:
    for p in m.get("parts", []): p["url"] = p["url"].replace("scenes/", "kscenes/", 1)
json.dump(toyo + kai, open(os.path.join(C.DATA, "scenes_all.json"), "w"), ensure_ascii=False)
print(len(toyo), "+", len(kai), "scenes")
