#!/usr/bin/env bash
# Build Spirula Studio (Vulkan, no GUI) on a Colab VM at a pinned commit: /content/spirula/src/build_vulkan/spirula (~10 min).
# The commit is the one our Toyosato comparison used. Log: /content/spirula/build.log
set -o pipefail
S=/content/spirula; C=${SPIRULA_COMMIT:-0817935ae32fe6c0dda3f9af2b6c1ef26bd402a7}
mkdir -p $S /etc/vulkan/icd.d
apt-get -qq update >/dev/null && apt-get -qq install -y libvulkan1 libvulkan-dev vulkan-tools ninja-build glslang-tools spirv-tools >/dev/null 2>&1 || exit 1
echo '{"file_format_version":"1.0.1","ICD":{"library_path":"/usr/lib64-nvidia/libEGL_nvidia.so.0","api_version":"1.4.312"}}' > /etc/vulkan/icd.d/nvidia_icd.json
export LD_LIBRARY_PATH=/usr/lib64-nvidia:$LD_LIBRARY_PATH XDG_RUNTIME_DIR=/tmp
# cached binary on Drive (links only system libraries): skips the ~10-20 min build on a fresh VM
B=$S/src/build_vulkan/spirula; CACHE=${GD:-gd:}work/spirula/spirula_${C:0:7}.tar
if [ ! -x $B ] && rclone copy $CACHE /content/ -q 2>/dev/null && tar xf /content/$(basename $CACHE) -C / 2>/dev/null \
   && $B train 3dgs --help --lang en >/dev/null 2>&1; then echo "spirula from Drive cache $CACHE"; exit 0; fi
[ -d $S/src/.git ] || git clone -q https://github.com/harry7557558/spirula-studio.git $S/src || exit 1
cd $S/src && git fetch -q origin && git checkout -q $C || exit 1
t=$(date +%s)
bash build_develop.bash -DSS_BACKEND=vulkan -DSS_BUILD_GUI=OFF -DSS_ENABLE_PATENTED=ON --allow-warnings > $S/build.log 2>&1
echo "spirula build rc=$? $(( $(date +%s)-t ))s at $C"
[ -x $B ] || exit 1
tar cf /content/$(basename $CACHE) $B && rclone copy /content/$(basename $CACHE) ${GD:-gd:}work/spirula/ -q 2>&1 | grep -v client_id; echo "cached $CACHE"
