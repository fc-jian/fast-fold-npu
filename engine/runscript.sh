#!/bin/bash
set -eo pipefail
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1
export PYTHONPATH=/opt/ff/framework:/opt/ff
export FF_NATIVE_LIB=/opt/ff/libffpair.so FF_FA2=1
export OPENDDE_KERNEL=0 LAYERNORM_TYPE=torch
export PROTENIX_ROOT_DIR=/assets MOL_ROOT_DIR=/assets OPENDDE_ROOT_DIR=/assets FF_WEIGHTS=/models
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-2}" MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONFAULTHANDLER=1
export TMPDIR=/tmp HOME=/tmp XDG_CACHE_HOME=/tmp/.cache
if [[ -r /usr/local/Ascend/cann-9.0.1/set_env.sh ]]; then
    source /usr/local/Ascend/cann-9.0.1/set_env.sh
elif [[ "$1" != --info && "$1" != --help ]]; then
    echo "Bind /usr/local/Ascend with the Ascend CANN 9.0.1 installation." >&2
    exit 2
fi
cd /tmp
exec /usr/bin/python3 -B -u /opt/ff/run.py "$@"
