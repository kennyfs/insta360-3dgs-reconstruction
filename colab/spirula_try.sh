#!/usr/bin/env bash
# Trial of Spirula Studio on a Colab GPU: (1) Vulkan on the NVIDIA driver + release binary sees the GPU,
# (2) build master (has the SLAM pass) without GUI, (3) SLAM frame extraction on one clip pulled from the workstation.
# Log: /content/spirula_try.log ; ends with SPIRULA_TRY_DONE
export RSYNC_RSH="ssh -i /root/.ssh/xfer -o IdentitiesOnly=yes -o StrictHostKeyChecking=accept-new -o BatchMode=yes -o ConnectTimeout=15"
WS=${WS_SSH:?}; S=/content/spirula; mkdir -p $S
{
  set -x
  bash /content/code/colab/setup_vm.sh >/dev/null 2>&1
  apt-get -qq update >/dev/null && apt-get -qq install -y libvulkan1 libvulkan-dev vulkan-tools ninja-build glslang-tools spirv-tools >/dev/null 2>&1; echo apt=$?
  NV=$(ls -d /usr/lib64-nvidia 2>/dev/null || dirname $(ldconfig -p | grep -m1 libGLX_nvidia.so.0 | awk '{print $NF}'))
  ls $NV | grep -iE "GLX_nvidia|vulkan|nvidia-gl" | head
  mkdir -p /etc/vulkan/icd.d
  echo '{"file_format_version":"1.0.0","ICD":{"library_path":"'$NV'/libGLX_nvidia.so.0","api_version":"1.3.0"}}' > /etc/vulkan/icd.d/nvidia_icd.json
  export LD_LIBRARY_PATH=$NV:$LD_LIBRARY_PATH
  vulkaninfo --summary 2>&1 | head -30
  cd $S && [ -x rel/spirula ] || { curl -sL -o rel.zip https://github.com/harry7557558/spirula-studio/releases/download/v2026.11.27/spirula-2026.11.27-ubuntu-vulkan-x86_64.zip && mkdir -p rel && cd rel && unzip -q -o ../rel.zip && cd ..; }
  ./rel/spirula sam devices --lang en 2>&1 | head -20 && echo VULKAN_OK || { echo VULKAN_FAILED; exit 0; }
  [ -d src ] || git clone -q --depth 1 https://github.com/harry7557558/spirula-studio.git src
  cd src && git log --oneline -1
  t=$(date +%s); bash build_develop.bash -DSS_BACKEND=vulkan -DSS_BUILD_GUI=OFF -DSS_ENABLE_PATENTED=ON --allow-warnings > $S/build.log 2>&1; echo build=$? $(( $(date +%s)-t ))s; tail -30 $S/build.log
  B=$S/src/build_vulkan/spirula; [ -x $B ] || { echo BUILD_FAILED; exit 0; }
  $B sam extract --help --lang en 2>&1 | grep -iE "slam" | head
  mkdir -p $S/raw && rsync -a $WS:spirula/ $S/raw/ && ls -la $S/raw
  t=$(date +%s); $B sam extract $S/raw/VID_20250615_163654_00_085.insv --slam -o $S/t085/images --report $S/t085/report.csv --lang en > $S/t085.log 2>&1; echo slam=$? $(( $(date +%s)-t ))s; tail -30 $S/t085.log
  find $S/t085 -maxdepth 3 | head -30; find $S/t085 -name "*.jpg" | wc -l
} > /content/spirula_try.log 2>&1
echo SPIRULA_TRY_DONE >> /content/spirula_try.log
