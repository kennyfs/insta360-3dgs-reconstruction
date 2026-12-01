#!/usr/bin/env bash
# Install git hooks that run scripts/privacy_check.sh before every commit and push (hooks are not versioned).
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
h=$(git rev-parse --git-path hooks)
mkdir -p "$h"
printf '#!/bin/sh\nexec "$(git rev-parse --show-toplevel)/scripts/privacy_check.sh" --staged\n' > "$h/pre-commit"
printf '#!/bin/sh\nexec "$(git rev-parse --show-toplevel)/scripts/privacy_check.sh" --msg "$1"\n' > "$h/commit-msg"
printf '#!/bin/sh\nexec "$(git rev-parse --show-toplevel)/scripts/privacy_check.sh" --push\n' > "$h/pre-push"
chmod +x "$h/pre-commit" "$h/commit-msg" "$h/pre-push"
echo "hooks installed in $h"
