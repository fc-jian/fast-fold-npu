#!/usr/bin/env python3
"""Ascend entry point with checked inputs, full-precision ranking and per-seed timing."""

# ruff: noqa: E402
import time

START = time.perf_counter()
import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import sys
from job_input import prepare_input

VERSION = "fast-fold-npu-0.6.0-dev3"
MODELS = {
    "protenix2": "protenix-v2.pt",
    "mol1": "mol-1-base.pt",
    "opendde_v2": "opendde_v2.pt",
}


SWITCHES = {
    "column-loads": "FF_COLUMN_LOADS",
    "shared-scratch": "FF_SHARED_SCRATCH",
    "self-attention": "FF_SELF_ATTENTION",
    "gate-norm": "FF_GATE_NORM",
    "gate-narrow": "FF_GATE_NARROW",
    "token-heads": "FF_TOKEN_HEADS",
    "token-gate": "FF_TOKEN_GATE",
    "output-gap": "FF_OUT_GAP",
    "update-norm": "FF_UPDATE_NORM",
    "split-proj": "FF_DN_SPLIT",
    "template-proj": "FF_TEMPLATE_PROJ",
    "bias-norm": "FF_BIAS_NORM",
    "bias-attention": "FF_BIAS_ATTENTION",
    "diffusion-attention": "FF_DN_ATTENTION",
    "diffusion-heads": "FF_DN_HEADS",
    "gate-project": "FF_GATE_PROJECT",
    "ordered-projection": "FF_ORDERED_PROJECTION",
    "attention-pipeline": "FF_ATTN_PIPELINE",
    "norm-project": "FF_NORM_PROJECT",
    "replay": "FF_GRAPH",
    "atom-cache": "FF_ATOM_CACHE",
    "segment": "FF_SEGMENT",
    "time-share": "FF_TIME_SHARE",
    "weights": "FF_LOAD",
    "attention-tiles": "FF_ATTN_TILES",
    "head-strip": "FF_HEAD_STRIP",
    "crop-tiles": "FF_CROP_TILES",
    "residual-rows": "FF_RESIDUAL_ROWS",
    "residual-norm": "FF_RESIDUAL_NORM",
    "residual-bias": "FF_RESIDUAL_BIAS",
    "wide-gate": "FF_WIDE_GATE",
    "attention-round": "FF_ATTN_ROUND",
    "template-mask": "FF_TEMPLATE_MASK",
    "msa-transition": "FF_MSA_TRANSITION",
    "msa-weight": "FF_MSA_WEIGHT",
    "memory": "FF_MEMORY",
    "batch-dot": "FF_BATCH_DOT",
    "direct-down": "FF_DIRECT_DOWN",
    "project-down": "FF_PROJECT_DOWN",
    "aux-pair": "FF_AUX_PAIR",
    "project-add": "FF_PROJECT_ADD",
    "output-proj": "FF_OUTPUT_PROJ",
    "pair-proj": "FF_PAIR_PROJ",
    "crop-norm": "FF_CROP_NORM",
    "head-layout": "FF_HEAD_LAYOUT",
    "transition-proj": "FF_TRANSITION_PROJ",
    "imports": "FF_IMPORTS",
    "eager-init": "FF_EAGER_INIT",
    "capture-cache": "FF_CAPTURE_CACHE",
    "scale-add": "FF_SCALE_ADD",
    "strided-gate": "FF_STRIDED_GATE",
    "condition": "FF_CONDITION",
    "windows": "FF_WINDOWS",
    "shared-pair": "FF_SHARE_Z",
    "diffusion-layout": "FF_DN_LAYOUT",
    "diffusion-proj": "FF_DN_UP",
    "diffusion-fa": "FF_DN_FA2",
    "diffusion-half": "FF_DN_HALF",
}


def parse(argv):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", choices=MODELS, default="opendde_v2")
    p.add_argument(
        "--engine", choices=("direct", "framework", "ascend"), default="ascend"
    )
    p.add_argument("--info", action="store_true")
    p.add_argument("--show-target", action="store_true")
    p.add_argument(
        "--run-after-target",
        action="store_true",
        help="Probe and then predict in a single cold process with --show-target",
    )
    p.add_argument("--job", type=Path)
    p.add_argument("--out", type=Path)
    p.add_argument(
        "--weights-dir",
        type=Path,
        default=Path(os.environ.get("FF_WEIGHTS", "/models")),
    )
    p.add_argument("--seed", type=int)
    p.add_argument("--seeds", help="Comma separated explicit seed list, one process")
    p.add_argument("--samples", type=int, default=5)
    p.add_argument("--min-cycle", type=int)
    p.add_argument("--max-cycle", type=int)
    p.add_argument("--steps", type=int)
    p.add_argument("--batch", type=int)
    p.add_argument("--chunk", type=int)
    p.add_argument(
        "--full-ccd",
        action="store_true",
        help="Always use the complete component dictionary",
    )
    p.add_argument("--disable", default="", help="Comma separated groups for ablation")
    a = p.parse_args(argv)
    a.disable = sorted(set(a.disable.split(","))) if a.disable else []
    if set(a.disable) - SWITCHES.keys() or (a.disable and a.engine != "ascend"):
        p.error("Use the ascend engine and select groups from " + ", ".join(SWITCHES))
    if a.seeds:
        if a.seed is not None:
            p.error("Use either --seed or --seeds")
        a.seeds = [int(k) for k in a.seeds.split(",")]
        if len(a.seeds) != len(set(a.seeds)):
            p.error("Duplicate seeds")
        a.seed = a.seeds[0]
    fast = a.engine == "ascend"
    if a.chunk is None:
        a.chunk = 1024 if fast or a.model == "protenix2" else 128
    if a.steps is None:
        a.steps = 144 if fast and a.model == "mol1" else 200
    if a.batch is None:
        a.batch = a.samples if fast or a.model != "mol1" else 1
    hi = 20 if a.model == "mol1" else 10
    lo = hi
    if a.min_cycle is None:
        a.min_cycle = min(lo, a.max_cycle if a.max_cycle is not None else lo)
    if a.max_cycle is None:
        a.max_cycle = max(hi, a.min_cycle)
    if not (
        1 <= a.min_cycle <= a.max_cycle
        and a.steps >= 1
        and 1 <= a.batch <= a.samples
        and a.chunk > 0
    ):
        p.error("Invalid cycles, steps, sample count or chunk size")
    if a.min_cycle != a.max_cycle and (
        not fast or a.model != "opendde_v2" or a.min_cycle < 3
    ):
        p.error("Adaptive cycles need OpenDDE v2 on Ascend with minimum >= 3")
    if a.run_after_target and (not a.show_target or a.info):
        p.error("--run-after-target requires --show-target and an inference job")
    if (not a.info and (not a.show_target or a.run_after_target)) and (
        not a.job or not a.out
    ):
        p.error("Specify --job and --out for inference")
    return a


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def validate(a, chains, scores, expected_atoms):
    import gemmi
    import numpy as np

    rows = []
    for pos in range(len(a.seeds) * a.samples):
        seed, i = a.seeds[pos // a.samples], pos % a.samples
        paths = list(a.out.glob(f"*/seed_{seed}/predictions/*_sample_{i}.cif"))
        if len(paths) != 1:
            raise ValueError(f"Missing or duplicate sample {i}, found {paths}")
        path = paths[0]
        s = gemmi.read_structure(str(path))
        if len(s) != 1:
            raise ValueError("Expected one coordinate model per CIF")
        actual = {}
        natoms = 0
        for c in s[0]:
            actual[c.name] = "".join(
                gemmi.find_tabulated_residue(r.name).one_letter_code for r in c
            )
            xyz = np.asarray([list(atom.pos) for r in c for atom in r])
            if xyz.size == 0 or not np.isfinite(xyz).all():
                raise ValueError(f"Invalid coordinates in {path}")
            natoms += len(xyz)
        if a.full_atom:
            if set(actual) != set(chains) or natoms != expected_atoms:
                raise ValueError(
                    f"Unexpected output chains/atoms {list(actual)}, {natoms}, expected {list(chains)}, {expected_atoms}"
                )
        elif actual != chains:
            raise ValueError(f"Observed chain/sequence mismatch at sample {i}")
        if not math.isfinite(scores[pos]):
            raise ValueError("Invalid ranking score")
        rows.append(
            dict(
                seed=seed,
                sample=i,
                ranking_score=scores[pos],
                cif=str(path.relative_to(a.out)),
                sha256=sha(path),
                atoms=natoms,
            )
        )
    with (a.out / "fold_ranking_scores.csv").open("x", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return rows, min(rows, key=lambda r: (-r["ranking_score"], r["seed"], r["sample"]))


def main(argv):
    a = parse(argv)
    for group in a.disable:
        os.environ[SWITCHES[group]] = "0"
    if a.info:
        from ff_abi import ABI_VERSION, LIBRARY, SIGNATURES

        print(
            json.dumps(
                dict(
                    version=VERSION,
                    native_library=LIBRARY,
                    native_abi=ABI_VERSION,
                    kernels=["ff_" + name for name in SIGNATURES],
                    switches=sorted(SWITCHES),
                    models=MODELS,
                    architecture="aarch64",
                    backend="torch_npu",
                    cann="9.0.1",
                    supported="full CCD, amino acids, DNA, RNA, ligands, ions, modifications, bonds, A3M files",
                )
            )
        )
        return
    if not a.show_target or a.run_after_target:
        case, chains, msa = prepare_input(a)
        a.complete_ccd = a.full_atom or a.full_ccd or a.use_templates
        if a.complete_ccd:
            root = Path(os.getenv("FFN_FULL_CCD", "/full"))
            if not (root / "common/components.cif.rdkit_mol.pkl").is_file():
                raise FileNotFoundError("Missing complete component dictionary")
            for key in ("MOL_ROOT_DIR", "OPENDDE_ROOT_DIR", "PROTENIX_ROOT_DIR"):
                os.environ[key] = str(root)
        length = sum(map(len, chains.values()))
        # Native segments reduce unmap costs on the supported inference sizes.
        # Expandable memory remains available for larger jobs and atom-rich inputs.
        memory = a.engine == "ascend" and os.getenv("FF_MEMORY", "1") == "1"
        fast_alloc = (
            memory
            and not a.full_atom
            and length <= (896 if a.model == "opendde_v2" else 1024)
        )
        config = "expandable_segments:" + str(length > 640 and not fast_alloc)
        if fast_alloc and length > 640:
            config += ",garbage_collection_threshold:0.75"
        os.environ.setdefault("PYTORCH_NPU_ALLOC_CONF", config)
    cache_deps = a.engine == "ascend" and os.getenv("FF_IMPORTS", "1") == "1"
    eager_init = False
    if (
        Path(__file__).parent == Path("/opt/ff")
        and os.getenv("FF_BYTECACHE", "1") == "1"
    ):
        import bytecache

        eager_init = cache_deps and os.getenv("FF_EAGER_INIT", "1") == "1"
        bytecache.install(
            dependencies=cache_deps, framework=a.model != "protenix2", eager=eager_init
        )
        if cache_deps:
            import gc

            # The import graph stays live for the entire request. Reduce
            # generation-0 scans until all model modules are in memory.
            thresholds = gc.get_threshold()
            gc.set_threshold(50000, *thresholds[1:])
    # Import order matters on this ARM64 combination of RDKit and CANN.
    import resource
    from rdkit import Chem  # noqa: F401
    import torch
    import torch_npu

    if not torch.npu.is_available() or torch.npu.device_count() != 1:
        raise RuntimeError("Require a single Slurm-assigned visible Ascend device")
    import ctypes

    torch.npu.set_device(0)
    dev = ctypes.c_int32(-1)
    rc = ctypes.CDLL("libascendcl.so").aclrtGetPhyDevIdByLogicDevId(
        0, ctypes.byref(dev)
    )
    if rc or str(dev.value) != os.environ.get("FF_PHYSICAL", str(dev.value)):
        raise RuntimeError(
            f"Allocation mismatch, ACL status {rc}, physical {dev.value}"
        )
    free, total = torch.npu.mem_get_info()
    target = dict(
        device=torch.npu.get_device_name(),
        eager_init=eager_init,
        available=free,
        capacity=total,
        torch=torch.__version__,
        torch_npu=torch_npu.__version__,
        physical=dev.value,
        local=os.getenv("ASCEND_RT_VISIBLE_DEVICES"),
        engine=a.engine,
        model=a.model,
        version=VERSION,
    )
    if a.show_target:
        if not (a.weights_dir / MODELS[a.model]).is_file():
            raise FileNotFoundError("Missing model weights")
        x = torch.ones((64, 64), device="npu", dtype=torch.bfloat16)
        if not (x @ x).float().cpu().eq(64).all():
            raise RuntimeError("BF16 matrix product self-test failed")
        if a.engine == "ascend" and os.getenv("FF_NATIVE_LIB"):
            from native_ops import Kernels

            kernels = Kernels(os.environ["FF_NATIVE_LIB"])
            if not kernels.gate(x, x * 0).float().cpu().eq(0.5).all():
                raise RuntimeError("Native gate self-test failed")
            target["native_test"] = "passed"
        target["bf16_test"] = "passed"
    print("TARGET", json.dumps(target), flush=True)
    if a.show_target and not a.run_after_target:
        return
    if a.run_after_target:
        size = sum(map(len, chains.values()))
        minimum = 52 if size > 700 else (25 if size > 400 else 12)
        if free < minimum * (2**30):
            raise RuntimeError("Insufficient NPU headroom for this token count")
    a.out = a.out.absolute()
    a.out.mkdir(parents=True, exist_ok=False)
    job = a.out / "input.json"
    job.write_text(json.dumps(case))
    weights = a.weights_dir / MODELS[a.model]
    if not weights.is_file():
        raise FileNotFoundError(weights)
    record = dict(
        target=target,
        disabled=a.disable,
        args=vars(a),
        input_sha256=sha(a.job),
        chain_lengths={k: len(v) for k, v in chains.items()},
        msa=msa,
        slurm=os.getenv("SLURM_JOB_ID"),
        tokens=sum(map(len, chains.values())),
        stage_s={"target_and_input": time.perf_counter() - START},
        passes=0,
        denoiser_calls=0,
        engine=a.engine,
        isolated=len(a.seeds) == 1,
        route={"phases": []},
        allocator=os.getenv("PYTORCH_NPU_ALLOC_CONF"),
    )

    def save(name):
        (a.out / name).write_text(
            json.dumps(record, indent=2, default=str, allow_nan=False)
        )

    if a.model == "protenix2":
        sys.path.insert(0, str(Path(__file__).parent / "ptlib"))
    if a.model == "mol1":
        from mol.runner import inference as official
    else:
        from runner import inference as official
    if cache_deps and "thresholds" in locals():
        gc.set_threshold(*thresholds)
    record["stage_s"]["imported"] = time.perf_counter() - START
    sys.argv = [
        official.__file__,
        "--load_checkpoint_path",
        str(weights),
        "--load_strict",
        "true",
        "--input_json_path",
        str(job),
        "--dump_dir",
        str(a.out),
        "--seeds",
        ",".join(map(str, a.seeds)),
        "--model.N_cycle",
        str(a.max_cycle),
        "--sample_diffusion.N_step",
        str(a.steps),
        "--sample_diffusion.N_sample",
        str(a.samples),
        "--use_template",
        str(a.use_templates).lower(),
        "--use_rna_msa",
        str(a.rna_msa).lower(),
        "--use_msa",
        str(any(msa.values())).lower(),
        "--need_atom_confidence",
        "false",
        "--device",
        "npu",
        "--dtype",
        "bf16",
        "--enable_tf32",
        "false",
        "--num_workers",
        "0",
        "--sorted_by_ranking_score",
        "false",
        "--infer_setting.sample_diffusion_chunk_size",
        str(a.batch),
        "--triangle_attention",
        "torch",
        "--triangle_multiplicative",
        "torch",
        "--infer_setting.dynamic_chunk_size",
        "false",
        "--infer_setting.chunk_size",
        str(a.chunk),
    ]
    if a.model == "protenix2":
        sys.argv[1:3] = ["--load_checkpoint_dir", str(weights.parent)]
        k = sys.argv.index("--device")
        del sys.argv[k : k + 2]
        sys.argv.extend(["--model_name", "protenix-v2", "--use_seeds_in_json", "false"])
        official.download_inference_cache = lambda configs: None
    elif a.model == "mol1":
        sys.argv.extend(["--use_seeds_in_json", "false"])
    else:
        sys.argv.extend(["--model_name", "opendde_v2", "--data.msa.msa_depth", "1280"])
    record.update(argv=sys.argv, source=official.__file__)
    save("started.json")
    if a.engine == "direct":
        official.run()
        return
    if a.engine == "ascend":
        import fast

        fast.prepare(a, record)
        if os.getenv("FF_LOAD", "1") == "1":
            import weights as fastweights

            fastweights.install(a, record, official)
    init = official.InferenceRunner.__init__
    predict = official.InferenceRunner.predict
    scores = []

    def initialize(self, configs):
        t = time.perf_counter()
        if a.use_templates:
            folder = Path(os.environ.get("FFN_MMCIF_DIR", "/mmcif"))
            if not folder.is_dir() or not any(folder.glob("*.cif")):
                raise ValueError(
                    "Template hits need a read-only local directory of template CIFs"
                )
            cfg = configs.data.template
            cfg.prot_template_mmcif_dir = str(folder)
            cfg.prot_template_cache_dir = ""
            cfg.fetch_remote = False
        init(self, configs)
        if list(map(int, self.configs.seeds)) != a.seeds:
            raise RuntimeError("Seed selection changed in the framework")
        assert (
            configs.load_strict
            and self.device.type == "npu"
            and next(self.model.parameters()).device.type == "npu"
        )
        assert self.configs.dtype == "bf16"
        torch.npu.synchronize()
        record["stage_s"]["initialize"] = time.perf_counter() - t
        print("model initialized", record["stage_s"], flush=True)
        record["parameters"] = sum(x.numel() for x in self.model.parameters())
        if a.engine == "ascend":
            import fast

            if a.model == "protenix2":
                from diffusion_ops import install_protenix

                install_protenix(self, record)
            else:
                fast.install(self, a, record)
        torch.npu.synchronize()
        record["stage_s"]["installed"] = time.perf_counter() - START

        def trunk(m, args, outputs):
            record["passes"] += 1
            record["trunk_shape"] = list(outputs[1].shape)
            record["trunk_dtype"] = str(outputs[1].dtype)

        def diffusion(m, args, outputs):
            record["denoiser_calls"] += 1
            record["diffusion_dtype"] = str(outputs.dtype)

        self.model.pairformer_stack.register_forward_hook(trunk)
        self.model.diffusion_module.register_forward_hook(diffusion)
        for key in ("get_pairformer_output", "sample_diffusion", "run_confidence_head"):
            if not hasattr(self.model, key):
                continue
            func = getattr(self.model, key)

            def timed(*args, _fn=func, _key=key, **kwargs):
                torch.npu.synchronize()
                t0 = time.perf_counter()
                result = _fn(*args, **kwargs)
                torch.npu.synchronize()
                elapsed = time.perf_counter() - t0
                record.setdefault("peak_by_stage", {})[_key] = (
                    torch.npu.max_memory_allocated()
                )
                record["stage_s"][_key] = record["stage_s"].get(_key, 0.0) + elapsed
                print(
                    _key,
                    elapsed,
                    "seconds",
                    "peak",
                    torch.npu.max_memory_allocated(),
                    flush=True,
                )
                return result

            setattr(self.model, key, timed)
        save("loaded.json")

    def measured(self, data):
        phases = record["route"]["phases"]
        seed = a.seeds[len(phases)]
        if (
            a.model == "opendde_v2"
            and int(data["input_feature_dict"]["inference_seed"]) != seed
        ):
            raise ValueError("Unexpected OpenDDE seed")
        if phases and a.engine == "ascend":
            self._ff_new_seed()
        before = dict(record["stage_s"])
        passes0, calls0 = record["passes"], record["denoiser_calls"]
        record["input_msa_rows"] = int(data["N_msa"])
        record["input_atoms"] = int(data["N_atom"])
        if a.use_templates:
            features = data["input_feature_dict"]
            record["template_features"] = {
                k: list(v.shape)
                for k, v in features.items()
                if "template" in k and hasattr(v, "shape")
            }
            record["template_masks"] = {
                k: int(v.sum().item())
                for k, v in features.items()
                if "template" in k and "mask" in k and hasattr(v, "sum")
            }
        if a.full_atom and not phases:
            record["tokens"] = int(data["N_token"])
        if int(data["N_token"]) != record["tokens"]:
            raise RuntimeError("Tokenization changed")
        torch.npu.synchronize()
        torch.npu.reset_peak_memory_stats()
        record["stage_s"]["ready"] = time.perf_counter() - START
        t = time.perf_counter()
        result = predict(self, data)
        torch.npu.synchronize()
        dt = time.perf_counter() - t
        record["stage_s"]["predict"] = before.get("predict", 0.0) + dt
        phase = dict(
            seed=seed,
            passes=record["passes"] - passes0,
            calls=record["denoiser_calls"] - calls0,
            steps=a.steps,
            samples=a.samples,
            predict=dt,
            allocated=torch.npu.max_memory_allocated(),
            reserved=torch.npu.max_memory_reserved(),
            convergence=list(record.get("convergence", [])),
        )
        for stage in (
            "get_pairformer_output",
            "sample_diffusion",
            "run_confidence_head",
        ):
            phase[stage] = record["stage_s"][stage] - before.get(stage, 0.0)
        if not (
            a.min_cycle <= phase["passes"] <= a.max_cycle
            and phase["calls"] == a.steps * math.ceil(a.samples / a.batch)
        ):
            raise ValueError("Unexpected evaluation count")
        phases.append(phase)
        print("PHASE", json.dumps(phase), flush=True)
        record.update(
            peak_allocated=max(p["allocated"] for p in phases),
            peak_reserved=max(p["reserved"] for p in phases),
        )
        for key in ("coordinate", "plddt", "pde", "pae"):
            val = result.get(key)
            if isinstance(val, torch.Tensor) and not bool(torch.isfinite(val).all()):
                raise ValueError(f"Non-finite {key}")
        scores.extend(float(r["ranking_score"]) for r in result["summary_confidence"])
        print(
            "predict",
            record["stage_s"],
            "passes",
            record["passes"],
            "calls",
            record["denoiser_calls"],
            flush=True,
        )
        save("predict.json")
        return result

    official.InferenceRunner.__init__ = initialize
    official.InferenceRunner.predict = measured
    official.run()
    record["stage_s"]["entry_through_save"] = time.perf_counter() - START
    if len(scores) != a.samples * len(a.seeds) or len(record["route"]["phases"]) != len(
        a.seeds
    ):
        raise RuntimeError("Incomplete inference")
    if record["denoiser_calls"] != len(a.seeds) * a.steps * math.ceil(
        a.samples / a.batch
    ):
        raise RuntimeError("Unexpected number of diffusion calls")
    record["candidates"], record["selected"] = validate(
        a, chains, scores, record["input_atoms"]
    )
    record["host_rss_kib"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    record["stage_s"]["validated"] = time.perf_counter() - START
    save("result.json")
    print(
        "RESULT",
        json.dumps(dict(selected=record["selected"], timings=record["stage_s"])),
        flush=True,
    )


if __name__ == "__main__":
    main(sys.argv[1:])
