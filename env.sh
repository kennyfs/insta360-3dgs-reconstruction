# source this: project environment on a CPU workstation, for one site at a time.
# Site: $SITE, else the name in the gitignored file .site (scripts/site.sh NAME switches), else toyosato.
# Order: local.env (private, machine-wide) -> sites/$SITE/site.env (public site settings) -> sites/$SITE/local.env (private).
# Private, machine-specific values (paths with the user id, addresses, account names) live only in the gitignored local.env files.
export REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
export SITE=${SITE:-$(cat "$REPO/.site" 2>/dev/null || echo toyosato)}
export SITE_DIR=$REPO/sites/$SITE
[ -d "$SITE_DIR" ] || echo "env.sh: no site directory $SITE_DIR" >&2
[ -f "$REPO/local.env" ] && . "$REPO/local.env"
[ -f "$SITE_DIR/site.env" ] && . "$SITE_DIR/site.env"
[ -f "$SITE_DIR/local.env" ] && . "$SITE_DIR/local.env"
export DATA=${DATA:?set DATA in local.env}      # big files of all sites (a large local disk, not backed up)
export T=${T:-$DATA/$SITE}                       # this site's workspace
export ENVD=${ENVD:-$DATA/env}                   # shared tools: venv, uv, wrangler, rclone, model weights
export XFER=${XFER:-$DATA/xfer}                  # landing zone for Colab -> workstation rsync (restricted key, all sites)
export UV_CACHE_DIR=$ENVD/uvcache
export UV_PYTHON_INSTALL_DIR=$ENVD/uvpython
export VIRTUAL_ENV=$ENVD/venv
export PATH=$ENVD/tools:$ENVD/venv/bin:$PATH
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-2} MKL_NUM_THREADS=${MKL_NUM_THREADS:-2} OPENBLAS_NUM_THREADS=${OPENBLAS_NUM_THREADS:-2} NUMEXPR_NUM_THREADS=${NUMEXPR_NUM_THREADS:-2}
export RCLONE_CONFIG=${RCLONE_CONFIG:-$HOME/.config/rclone/rclone.conf}
export GD=${GD:-gd:}                             # rclone root of the site's Drive folder (raw inputs read-only; outputs in ${GD}work/)
export GOMAXPROCS=8                              # cap Go runtime threads (rclone) on the 144-core workstation
