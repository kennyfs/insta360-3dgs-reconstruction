#!/usr/bin/env bash
B=/content/spirula/src/build_vulkan/spirula; tar cf /content/spirula_0817935.tar $B && rclone copy /content/spirula_0817935.tar ${GD:-gd:}work/spirula/ -q 2>&1 | grep -v client_id; echo CACHE_DONE > /content/cache_up.log
