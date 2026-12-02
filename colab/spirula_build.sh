#!/usr/bin/env bash
# Build Spirula Studio (Vulkan, no GUI) on a Colab VM at a pinned commit: /content/spirula/src/build_vulkan/spirula (~10 min).
# The commit is the one our Toyosato comparison used. Log: /content/spirula/build.log
set -o pipefail
S=/content/spirula; C=${SPIRULA_COMMIT:-0817935ae32fe6c0dda3f9af2b6c1ef26bd402a7}
mkdir -p $S /etc/vulkan/icd.d
apt-get -qq update >/dev/null && apt-get -qq install -y libvulkan1 libvulkan-dev vulkan-tools ninja-build glslang-tools spirv-tools >/dev/null 2>&1 || exit 1
echo '{"file_format_version":"1.0.1","ICD":{"library_path":"/usr/lib64-nvidia/libEGL_nvidia.so.0","api_version":"1.4.312"}}' > /etc/vulkan/icd.d/nvidia_icd.json
export LD_LIBRARY_PATH=/usr/lib64-nvidia:$LD_LIBRARY_PATH XDG_RUNTIME_DIR=/tmp
[ -d $S/src/.git ] || git clone -q https://github.com/harry7557558/spirula-studio.git $S/src || exit 1
cd $S/src && git fetch -q origin && git checkout -q $C || exit 1
t=$(date +%s)
bash build_develop.bash -DSS_BACKEND=vulkan -DSS_BUILD_GUI=OFF -DSS_ENABLE_PATENTED=ON --allow-warnings > $S/build.log 2>&1
echo "spirula build rc=$? $(( $(date +%s)-t ))s at $C"
[ -x $S/src/build_vulkan/spirula ]
