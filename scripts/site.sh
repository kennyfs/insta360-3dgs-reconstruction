#!/usr/bin/env bash
# Show or switch the current site (the gitignored file .site; env.sh reads it when $SITE is not set).
# Usage: scripts/site.sh            -> print the current site and the known ones
#        scripts/site.sh NAME       -> switch; creates sites/NAME/ if missing (a private site: also list it in .git/info/exclude)
set -euo pipefail
cd "$(dirname "$0")/.."
if [ $# -eq 0 ]; then echo "current: $(cat .site 2>/dev/null || echo toyosato)"; echo "sites: $(ls sites | tr '\n' ' ')"; exit 0; fi
mkdir -p "sites/$1"; echo "$1" > .site; echo "site: $1"
