# source this: Kaigake project environment on a CPU workstation.
# Private, machine-specific values (paths with the user id, addresses, account names) live in the gitignored local.env.
export REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
[ -f "$REPO/local.env" ] && . "$REPO/local.env"
export T=${T:-/tmp/$USER/kaigake}          # volatile tmpfs workspace (lost on reboot; files idle >3 days are deleted)
export XFER=${XFER:-/tmp/$USER/xfer}       # landing zone for Colab -> workstation rsync
export UV_CACHE_DIR=$T/uvcache
export UV_PYTHON_INSTALL_DIR=$T/uvpython
export VIRTUAL_ENV=$T/venv
export PATH=$T/tools:$T/venv/bin:$PATH
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-2} MKL_NUM_THREADS=${MKL_NUM_THREADS:-2} OPENBLAS_NUM_THREADS=${OPENBLAS_NUM_THREADS:-2} NUMEXPR_NUM_THREADS=${NUMEXPR_NUM_THREADS:-2}
export RCLONE_CONFIG=${RCLONE_CONFIG:-$HOME/.config/rclone/kaigake.conf}   # own config file; never edit the shared rclone.conf
export GD=gk:                              # rclone root = Drive folder 'kaigake' (raw inputs read-only; outputs in gk:work/)
export GOMAXPROCS=8                        # cap Go runtime threads (rclone) on the 144-core workstation
