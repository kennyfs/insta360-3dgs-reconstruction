#!/usr/bin/env bash
# One-off: holdout PSNR of the same splats after SPZ vs SOG compression (decoded back to PLY with splat-transform).
# Env: SRC (Drive dir with scene.ply, out.sog, NAME_0.spz, NAME_1.spz), NAME (data dir /content/s_NAME). Log /content/fmt_eval.log
{ cd /content/st; export LD_LIBRARY_PATH=/usr/lib64-nvidia:$LD_LIBRARY_PATH XDG_RUNTIME_DIR=/tmp
  rclone copy ${GD:-gd:}${SRC:?} /content/st/in -q 2>&1 | grep -v client_id; ls -la in
  node_modules/.bin/splat-transform -w in/out.sog sog.ply 2>&1 | tail -1
  node_modules/.bin/splat-transform -w in/${NAME:?}_0.spz in/${NAME}_1.spz spz.ply 2>&1 | tail -1
  cd /content/code/colab
  for f in /content/st/in/scene.ply /content/st/spz.ply /content/st/sog.ply; do
    python eval_ply.py $f /content/s_$NAME/holdout.json /content/s_$NAME /content/st/eval_$(basename $f .ply).json 2>&1 | tail -1
    python -c "import json,sys; r=json.load(open(sys.argv[1])); print(sys.argv[1], 'n', r['n_splats'], 'psnr', round(r['psnr'],3), 'cc', round(r['psnr_cc'],3))" /content/st/eval_$(basename $f .ply).json
  done; } > /content/fmt_eval.log 2>&1
echo FMT_EVAL_DONE >> /content/fmt_eval.log
