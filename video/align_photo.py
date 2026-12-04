# align_photo.py: render the m1_x1 view at a site pose and compare it with the user's photo (side by side and a 50 % blend).
#   python3 align_photo.py NAME u,v,z,heading,pitch,fov PHOTO   (heading as editor/viewer: 0 = +u, 90 = +v); writes WORK/align/
import sys
from PIL import Image
import os
import lab
A = f"{lab.config.WORK}/align"; os.makedirs(A, exist_ok=True)
name, q, photo = sys.argv[1], [float(x) for x in sys.argv[2].split(",")], sys.argv[3]
lab.frame("m1_x1", q[:3], 90 - q[3], q[4], q[5]); lab.shot(f"{A}/{name}.jpg")
r = Image.open(f"{A}/{name}.jpg").convert("RGB").resize((960, 540)); p = Image.open(photo).convert("RGB").resize((960, 540))
o = Image.new("RGB", (1920, 1080)); o.paste(r, (0, 0)); o.paste(p, (960, 0)); o.paste(Image.blend(r, p, 0.5), (480, 540)); o.save(f"{A}/cmp_{name}.jpg", quality=88)
print(f"{A}/cmp_{name}.jpg")
