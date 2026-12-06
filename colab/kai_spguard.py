# Stop a Spirula train process that lingers after training (its built-in viewer keeps it alive by default).
# Usage on the VM: nohup python3 kai_spguard.py DATA_DIR [GRACE_S=180] [LOG] &
# LOG: watch only this log (needed when runs follow each other: an earlier run's "complete" must not end the next).
# Waits until a Spirula log says "Training complete" (and run.ply exists), waits GRACE_S, then sends SIGTERM to
# processes whose cmdline contains "spirula", "train" and "--data DATA_DIR". Exits after that.
import glob, os, re, signal, sys, time
D = sys.argv[1].rstrip("/"); grace = int(sys.argv[2]) if len(sys.argv) > 2 else 180
LOGS = [sys.argv[3]] if len(sys.argv) > 3 else None
def done():
    for f in LOGS or glob.glob("/content/kd/logs/train_*.log") + glob.glob("/content/kai_train_*.log"):
        try:
            with open(f, "rb") as fh:
                fh.seek(max(0, os.path.getsize(f) - 200000)); t = fh.read().decode("utf8", "replace")
            if re.search(r"training complete", t, re.I): return True
        except OSError: pass
    return False
def procs():
    out = []
    for p in glob.glob("/proc/[0-9]*/cmdline"):
        try: a = open(p, "rb").read().split(b"\0")
        except OSError: continue
        a = [x.decode("utf8", "replace") for x in a if x]
        if a and "spirula" in os.path.basename(a[0]) and "train" in a and "--data" in a:
            i = a.index("--data")
            if i + 1 < len(a) and a[i + 1].rstrip("/") == D: out.append(int(p.split("/")[2]))
    return out
while not done(): time.sleep(30)
print(time.strftime("%T"), "training complete seen; waiting", grace, "s", flush=True)
time.sleep(grace)
ps = procs(); print(time.strftime("%T"), "still running:", ps, flush=True)
for pid in ps:
    try: os.kill(pid, signal.SIGTERM)
    except OSError as e: print("kill", pid, e)
