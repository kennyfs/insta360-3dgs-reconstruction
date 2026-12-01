#!/usr/bin/env bash
# Coverage-index proxies: decode keyframes only (every 16th frame), crude dual-fisheye -> equirect 1024x512.
# Usage: make_proxies.sh SEG   (e.g. 083). Reads $T/raw/insta360_videos, writes $T/proxy/SEG/eq_%05d.jpg
# Output frame k corresponds to source frame index GOP*k (GOP = 16 at 29.97/25 fps, 12 for Kaigake at 24 fps), both lenses.
set -euo pipefail
seg=$1
src=$T/raw/insta360_videos
f00=$(ls $src/VID_*_00_${seg}.insv)
f10=${f00/_00_/_10_}
out=$T/proxy/$seg
mkdir -p "$out"
ffmpeg -hide_banner -v error -y -threads 2 -skip_frame nokey -i "$f00" -threads 2 -skip_frame nokey -i "$f10" \
  -filter_threads 2 -filter_complex_threads 2 -filter_complex \
  "[0:v]scale=720:720:threads=1,transpose=1[a];[1:v]scale=720:720:threads=1,transpose=2[b];[a][b]hstack,v360=input=dfisheye:output=e:ih_fov=200:iv_fov=200:w=1024:h=512" \
  -fps_mode passthrough -threads 2 -q:v 4 "$out/eq_%05d.jpg"
echo "$seg $(ls $out | wc -l)"
