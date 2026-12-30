"""Index the two pinned CCD files once for unmodified, standard proteins."""

import hashlib
import json
import mmap
import os
from pathlib import Path
import pickle
import re
import shutil

from rdkit import Chem  # noqa: F401

codes = set(
    "ALA ARG ASN ASP CYS GLN GLU GLY HIS ILE LEU LYS MET PHE PRO SER THR TRP TYR VAL UNK".split()
)
root = Path(os.environ["ROOT"])
out = Path(os.environ["OUT"]) / "protein"
common = out / "common"
common.mkdir(parents=True, exist_ok=False)
hashes = {
    Path(p).name: h
    for h, p in [
        s.split()
        for s in Path(__file__).with_name("assets.sha256").read_text().splitlines()
    ]
}


def sha(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


for file in (root / "assets/common").iterdir():
    if sha(file) != hashes[file.name]:
        raise ValueError(f"Checksum mismatch for {file}")
    if not file.name.startswith("components.cif"):
        shutil.copy2(file, common / file.name)
copied = {}
with (
    (root / "assets/common/components.cif").open("rb") as stream,
    mmap.mmap(stream.fileno(), 0, access=mmap.ACCESS_READ) as db,
):
    starts = [
        (m.group(1).decode("ascii"), m.start())
        for m in re.finditer(rb"^data_([^\s]+)\s", db, re.M)
    ]
    starts.append(("END", len(db)))
    with (common / "components.cif").open("xb") as outcif:
        for (code, a), (_, b) in zip(starts, starts[1:]):
            if code in codes:
                assert code not in copied
                copied[code] = hashlib.sha256(db[a:b]).hexdigest()
                outcif.write(db[a:b])
assert set(copied) == codes, codes - set(copied)
p = Path("components.cif.rdkit_mol.pkl")
with (root / "assets/common" / p).open("rb") as f:
    mols = pickle.load(f)
subset = {k: v for k, v in mols.items() if k in codes}
assert set(subset) == codes, codes - set(subset)
with (common / p).open("xb") as f:
    pickle.dump(subset, f, protocol=4)
with (common / p).open("rb") as f:
    restored = pickle.load(f)
for code, m in subset.items():
    m2 = restored[code]
    assert pickle.dumps(m) == pickle.dumps(m2), f"RDKit round trip mismatch for {code}"
    assert m.GetNumAtoms() == m2.GetNumAtoms()
(out / "checkpoint").mkdir()
for k in ("mol-1-base.pt", "opendde_v2.pt", "protenix-v2.pt"):
    (out / "checkpoint" / k).symlink_to("../../models/" + k)
(out / "index.json").write_text(
    json.dumps(
        {
            "blocks": copied,
            "source": {k: v for k, v in hashes.items() if k.startswith("components")},
        },
        indent=2,
    )
)
(out / "FILES.sha256").write_text(
    "".join(
        f"{sha(f)}  {f.relative_to(out)}\n"
        for f in sorted(common.iterdir()) + [out / "index.json"]
    )
)
print(
    len(subset),
    "of",
    len(mols),
    "molecules. Checksums",
    (out / "FILES.sha256").read_text(),
)
