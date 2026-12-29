#!/usr/bin/env bash
# Build using a separate, fresh output directory. Do not pass a populated environment as OUT.
set -euo pipefail
project="$(cd "$(dirname "$0")/.." && pwd)"
export SRC="$project/engine"
export FF_OPS="$project/third_party/fast-fold-ascend-ops"
if [[ ! -f "$FF_OPS/compile.sh" ]]; then
    echo "Missing Ascend ops. Run git submodule update --init --recursive." >&2
    exit 2
fi
if [[ -e "$project/.git" ]]; then
    expected="$(git -C "$project" rev-parse HEAD:third_party/fast-fold-ascend-ops)"
    actual="$(git -C "$FF_OPS" rev-parse HEAD)"
    if [[ "$expected" != "$actual" ]]; then
        echo "Operator revision differs from the gitlink. Run git submodule update --init." >&2
        exit 2
    fi
fi
export ROOT="$(realpath "${1:?usage: bash build/pack.sh STAGING_DIR NEW_BUILD_DIR}")"
mkdir "${2:?missing new build directory}"
OUT="$(realpath "$2")"; export OUT
rt="${APPTAINER:-apptainer}"
threads="${SLURM_CPUS_PER_TASK:-4}"
export FFN_ENV="${FFN_ENV:-$ROOT/env}"
export APPTAINER_CACHEDIR="$OUT/cache" APPTAINER_TMPDIR="$OUT/tmp"
mkdir "$OUT/cache" "$OUT/tmp"
[[ "$(uname -m)" = aarch64 ]]
(cd "$ROOT/assets" && sha256sum --check "$project/build/assets.sha256")
bash "$FF_OPS/compile.sh" "$OUT"
"$FFN_ENV/bin/python" -B "$project/build/subset.py"
(cd "$OUT/protein" && sha256sum -c FILES.sha256)
sif="$OUT/fast-fold-npu-0.2.1-aarch64-lean-zstd.sif"
python3.11 -B "$project/build/pack.py"
python3.11 -B -m compileall -q -j "$threads" --invalidation-mode unchecked-hash \
    -x '/site-packages/|/opt/ff/framework/' \
    -s "$OUT/rootfs" -p / "$OUT/rootfs/opt" "$OUT/rootfs/usr" > "$OUT/bytecode.log"
python3.11 -B "$SRC/bytecache.py" "$OUT/rootfs" --slim
cd "$OUT"
"$rt" build --mksquashfs-args "-comp zstd -Xcompression-level 18 -b 1M -mem 256M -processors $threads" "$sif" rootfs
"$rt" inspect --json --all "$sif" > metadata.json
python3.11 -B - <<'PY'
import json
from pathlib import Path
attrs=json.loads(Path("metadata.json").read_text())["data"]["attributes"]
if "from: rootfs" not in attrs["deffile"].lower().splitlines():
    raise ValueError("Rebuild from a relative rootfs before distributing the image")
PY
sha256sum "$(basename "$sif")" | tee image.sha256
"$rt" run --cleanenv --no-home --pwd /tmp "$sif" --info
