# scan.py: python3 scan.py SCENE u,v,h BEARING PITCH FOV Y [X0 X1 STEP] -> site points under a row of pixels
import sys, lab
sid = sys.argv[1]; pos = [float(v) for v in sys.argv[2].split(",")]; b, pt, fov, y = map(float, sys.argv[3:7])
x0, x1, st = (int(v) for v in sys.argv[7:10]) if len(sys.argv) > 7 else (40, 1900, 60)
lab.frame(sid, pos, b, pt, fov)
for x in range(x0, x1, st):
    r = lab.pick(sid, x, y); print(x, r and [round(v, 2) for v in r])
