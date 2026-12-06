#!/usr/bin/env bash
# Publish a viewer folder (VIEWER, default $T/viewer: index.html, *.js, lib/, scenes/, scenes.json, site.json) to Cloudflare Pages.
# Needs in local.env: CLOUDFLARE_ACCOUNT_ID, CLOUDFLARE_TOKEN_FILE (API token with Pages edit), PAGES_PROJECT.
# First time only: wrangler pages project create "$PAGES_PROJECT" --production-branch main --force
#   (--force = classic Pages; without it wrangler 4 delegates to Workers and fails for a plain asset folder).
# wrangler lives in $ENVD/tools/wrangler (npm install wrangler@4). Files must be <= 25 MB each.
set -euo pipefail
cd "$(dirname "$0")/.." && . ./env.sh
export CLOUDFLARE_API_TOKEN=$(tr -d ' \r\n' < "${CLOUDFLARE_TOKEN_FILE:?}") CLOUDFLARE_ACCOUNT_ID=${CLOUDFLARE_ACCOUNT_ID:?}
export WRANGLER_SEND_METRICS=false XDG_CONFIG_HOME=$ENVD/tools/wrangler/.config
V=${VIEWER:-$T/viewer}
[ -f "$V/site.json" ] || { [ -f "$SITE_DIR/viewer/site.json" ] && cp "$SITE_DIR/viewer/site.json" "$V/"; } || true   # title, about, scene names
big=$(find "$V" -type f -size +25M | head -1); [ -z "$big" ] || { echo "file over 25 MB: $big"; exit 1; }
cd "$T"   # not a git repo: wrangler would otherwise attach the repo's commit info
"$ENVD/tools/wrangler/node_modules/.bin/wrangler" pages deploy "$V" --project-name "${PAGES_PROJECT:?}" --branch main \
  --commit-dirty=true --commit-message "${1:-viewer update}" 2>&1 | sed 's/\x1b\[[0-9;]*m//g' | grep -v '^$' | tail -4
