"""Normalize one native or AF3-style input. No ML imports or network access."""

from hashlib import sha256
import gzip
import json
import re
import string

POLYMERS = ("proteinChain", "dnaSequence", "rnaSequence")
ALIASES = {"protein": "proteinChain", "dna": "dnaSequence", "rna": "rnaSequence"}


def _file(base, path):
    if not isinstance(path, str) or not path or "://" in path:
        raise ValueError("Expected a local file path")
    value = (base / path).resolve(strict=True)
    if not value.is_file():
        raise ValueError(f"Expected a regular file: {value}")
    return value


def _alignment(data, field, base):
    path = data.pop(field + "Path", None)
    if path:
        if data.get(field):
            raise ValueError(f"Choose {field} or {field}Path, not both")
        file = _file(base, path)
        if file.suffix.lower() == ".gz":
            with gzip.open(file, "rt", encoding="utf-8") as handle:
                text = handle.read()
        else:
            text = file.read_text(encoding="utf-8")
        if not text.lstrip().startswith(">"):
            raise ValueError(f"Empty or invalid A3M: {file.name}")
        data[field] = text
    if field in data and not isinstance(data[field], str):
        raise ValueError(f"Invalid {field}")


def normalize(raw, base, expose=str):
    """Resolve paths relative to the request file. expose stages file-based ligands."""
    if isinstance(raw, list):
        if len(raw) != 1:
            raise ValueError("Provide one request per execution")
        raw = raw[0]
    if not isinstance(raw, dict) or not re.fullmatch(
        "[A-Za-z0-9][A-Za-z0-9_.-]*", raw.get("name", "")
    ):
        raise ValueError("Expected a safe request name")
    if raw.get("userCCD") or raw.get("userCCDPath"):
        raise ValueError("For non-CCD compounds supply SMILES or a FILE_ ligand")
    job = {
        k: v
        for k, v in raw.items()
        if k not in ("dialect", "version", "sequences", "bondedAtomPairs")
    }
    job["sequences"] = []
    chains, locations = {}, {}
    if not isinstance(raw.get("sequences"), list) or not raw["sequences"]:
        raise ValueError("No entities")
    for pos, entry in enumerate(raw["sequences"], 1):
        if not isinstance(entry, dict) or len(entry) != 1:
            raise ValueError("Expected one entity per entry")
        key, fields = next(iter(entry.items()))
        kind = ALIASES.get(key, key)
        if kind not in (*POLYMERS, "ligand", "ion") or not isinstance(fields, dict):
            raise ValueError(f"Unsupported entity {key}")
        d = fields.copy()
        ids = d.get("id")
        if isinstance(ids, str):
            ids = [ids]
        copies = d.get("count", len(ids) if isinstance(ids, list) else 1)
        if type(copies) is not int or copies < 1:
            raise ValueError("Invalid count")
        if ids is None:
            ids = [
                c
                for c in string.ascii_uppercase + string.ascii_lowercase
                if c not in chains
            ][:copies]
        if not isinstance(ids, list) or len(ids) != copies:
            raise ValueError("Specify one unique chain ID per copy")
        d.update(id=ids, count=copies)
        if kind in POLYMERS:
            if not re.fullmatch("[A-Z]+", d.get("sequence", "")):
                raise ValueError("Expected a one-letter sequence")
            if d.get("templates"):
                raise ValueError(
                    "Precompute template hits and use the original template workflow"
                )
            d.pop("templates", None)
            for mod in d.setdefault("modifications", []):
                label = "ptmType" if kind == "proteinChain" else "modificationType"
                if mod.get(label) and not mod[label].startswith("CCD_"):
                    mod[label] = "CCD_" + mod[label]
            if d.get("msa"):
                folder = d["msa"].get("precomputed_msa_dir")
                if not folder:
                    raise ValueError("Expected msa.precomputed_msa_dir")
                root = base / folder
                d.pop("msa")
                for attr, name in (
                    ("unpairedMsaPath", "non_pairing.a3m"),
                    ("pairedMsaPath", "pairing.a3m"),
                ):
                    if (root / name).is_file():
                        if d.get(attr):
                            raise ValueError("Ambiguous MSA inputs")
                        d[attr] = str((root / name).resolve())
                if not d.get("unpairedMsaPath") and not d.get("pairedMsaPath"):
                    raise FileNotFoundError(f"No A3M in {root}")
            for field in ("unpairedMsa", "pairedMsa"):
                _alignment(d, field, base)
            if d.get("templatesPath"):
                file = _file(base, d["templatesPath"])
                if kind != "proteinChain" or file.suffix not in {".hhr", ".a3m"}:
                    raise ValueError(
                        "Only .hhr and .a3m protein template hits are supported"
                    )
                d["templatesPath"] = expose(file)
            if kind != "proteinChain" and d.get("pairedMsa"):
                raise ValueError("Paired alignments are for protein chains")
            if kind == "dnaSequence" and d.get("unpairedMsa"):
                raise ValueError("The upstream DNA featurizer does not take alignments")
        if kind == "ligand":
            if sum(bool(d.get(k)) for k in ("ccdCodes", "smiles", "ligand")) != 1:
                raise ValueError("Use exactly one ligand representation")
            if d.get("ccdCodes"):
                codes = d.pop("ccdCodes")
                if not isinstance(codes, list) or not all(
                    re.fullmatch("[A-Za-z0-9]+", c) for c in codes
                ):
                    raise ValueError("Expected a list of CCD codes")
                d["ligand"] = "CCD_" + "_".join(codes)
            elif d.get("smiles"):
                d["ligand"] = d.pop("smiles")
            if d["ligand"].startswith("FILE_"):
                d["ligand"] = "FILE_" + expose(_file(base, d["ligand"][5:]))
        if kind == "ion" and not d.get("ion"):
            raise ValueError("Missing ion")
        for i, ch in enumerate(ids, 1):
            if (
                not isinstance(ch, str)
                or not re.fullmatch("[a-zA-Z][a-zA-Z0-9]*", ch)
                or ch in chains
            ):
                raise ValueError("Invalid or duplicate chain ID")
            chains[ch] = d.get("sequence", "")
            locations[ch] = pos, i
        job["sequences"].append({kind: d})
    for pair in raw.get("bondedAtomPairs") or []:
        if len(pair) != 2:
            raise ValueError("A bond requires two endpoints")
        bond = {}
        for i, (chain, site, atom) in enumerate(pair, 1):
            entity, copy = locations[chain]
            bond.update(
                {
                    f"entity{i}": entity,
                    f"copy{i}": copy,
                    f"position{i}": site,
                    f"atom{i}": atom,
                }
            )
        job.setdefault("covalent_bonds", []).append(bond)
    return job, chains


def prepare_input(a):
    job, chains = normalize(json.loads(a.job.read_bytes()), a.job.resolve().parent)
    declared = job.pop("modelSeeds", []) or []
    if a.seed is None:
        if not isinstance(declared, list) or len(declared) > 1:
            raise ValueError("Pass --seeds explicitly for multiple seeds")
        a.seed = int(declared[0]) if declared else 101
    a.seeds = a.seeds or [a.seed]
    if any(s < 0 or s >= 2**32 for s in a.seeds):
        raise ValueError("Expected unsigned 32-bit seeds")
    msa = {}
    a.full_atom = bool(job.get("covalent_bonds"))
    a.rna_msa = False
    a.use_templates = any(
        e.get("proteinChain", {}).get("templatesPath") for e in job["sequences"]
    )
    for entry in job["sequences"]:
        kind, d = next(iter(entry.items()))
        if (
            kind != "proteinChain"
            or d.get("modifications")
            or not re.fullmatch("[ACDEFGHIKLMNPQRSTVWYX]+", d.get("sequence", ""))
        ):
            a.full_atom = True
        for ch in d["id"]:
            msa[ch] = {
                k: sha256(d[k].encode()).hexdigest()
                for k in ("unpairedMsa", "pairedMsa")
                if d.get(k)
            }
            if kind == "rnaSequence" and msa[ch]:
                a.rna_msa = True
    return [job], chains, msa
