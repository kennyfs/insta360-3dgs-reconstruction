#!/usr/bin/env bash
# Spirula SLAM frame extraction on clips in /content/spirula/raw (Vulkan via the EGL ICD, which works headless on Colab).
# Env: CLIPS (space-separated _00_ .insv names), OVERLAP (default 0.8). Log /content/spirula_slam.log, ends SPIRULA_SLAM_DONE
echo '{"file_format_version":"1.0.1","ICD":{"library_path":"/usr/lib64-nvidia/libEGL_nvidia.so.0","api_version":"1.4.312"}}' > /etc/vulkan/icd.d/nvidia_icd.json
export LD_LIBRARY_PATH=/usr/lib64-nvidia:$LD_LIBRARY_PATH XDG_RUNTIME_DIR=/tmp
B=/content/spirula/src/build_vulkan/spirula; S=/content/spirula
{
for c in $CLIPS; do
  n=$(echo $c | grep -oE "_[0-9]{3}\.insv" | tr -dc 0-9)
  t=$(date +%s); $B sam extract $S/raw/$c --slam --slam-overlap ${OVERLAP:-0.8} -o $S/s$n/images --report $S/s$n/report.csv --lang en 2>&1 | tail -40
  echo "slam $n rc=$? $(( $(date +%s)-t ))s"; find $S/s$n -maxdepth 2 | head; find $S/s$n -name "*.jpg" | wc -l; ls -la $S/s$n/tracks 2>/dev/null
done
} > /content/spirula_slam.log 2>&1
echo SPIRULA_SLAM_DONE >> /content/spirula_slam.log
