#!/usr/bin/env python3
"""One offline fold per process. Host dependencies are Apptainer and Python 3.11+."""

import argparse
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import time

from checkpoints import MODELS, verify, digest

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "engine"))
from job_input import normalize  # noqa: E402


def selection(env):
    allocation = env.get("SLURM_STEP_GPUS") or env.get("SLURM_JOB_GPUS")
    if env.get("SLURM_JOB_ID") and not allocation:
        raise ValueError("No Ascend allocation found in this Slurm step")
    physical = allocation or env.get("FFN_DEVICE")
    if not physical or not physical.isdigit():
        raise ValueError(
            "Use one numeric device per Slurm step or set FFN_DEVICE on a standalone server"
        )
    if allocation and physical not in env.get("SLURM_JOB_GPUS", allocation).split(","):
        raise ValueError("Device outside allocation")
    local = (
        (
            env.get("ASCEND_RT_VISIBLE_DEVICES")
            or env.get("CUDA_VISIBLE_DEVICES")
            or physical
        )
        if allocation
        else physical
    )
    if not local.isdigit():
        raise ValueError("Select one visible NPU")
    return physical, local


def bind(path, dest, mode="ro"):
    path = str(path.resolve(strict=True))
    if re.search(r"[:,\r\n]", path):
        raise ValueError("Bind mount paths cannot contain a comma, colon or newline")
    return ["--bind", f"{path}:{dest}:{mode}"]


def stage(job, directory):
    """Read files on the host. Expose only this request and any explicitly supplied ligand files."""

    def expose(file):
        name = f"asset-{digest(file)}{file.suffix}"
        if not re.fullmatch(r"asset-[0-9a-f]{64}\.[A-Za-z0-9]+", name):
            raise ValueError("Expected an alphanumeric file extension")
        if not (directory / name).exists():
            shutil.copyfile(file, directory / name)
        return "/in/" + name

    request, chains = normalize(
        json.loads(job.read_bytes()), job.resolve().parent, expose
    )
    (directory / "request.json").write_text(
        json.dumps(request, allow_nan=False), encoding="utf-8"
    )
    return request, chains


def execute(args):
    runtime = os.environ.get("APPTAINER", "apptainer")
    if not args.image:
        raise ValueError("Specify --image or set FFN_IMAGE")
    image = Path(args.image).expanduser().resolve(strict=True)
    env = {
        k: v
        for k, v in os.environ.items()
        if not k.startswith(("APPTAINERENV_", "SINGULARITYENV_"))
        and k
        not in {
            "APPTAINER_BIND",
            "APPTAINER_BINDPATH",
            "SINGULARITY_BIND",
            "SINGULARITY_BINDPATH",
        }
    }
    cmd = [
        runtime,
        "run",
        "--cleanenv",
        "--no-home",
        "--no-mount",
        "hostfs,bind-paths,cwd",
        "--pwd",
        "/tmp",
    ]
    if args.action == "info":
        subprocess.run([*cmd, str(image), "--info"], env=env, check=True)
        return
    if not args.weights:
        raise ValueError("Specify --weights or set FFN_WEIGHTS")
    models = Path(args.weights).expanduser().resolve(strict=True)
    verify(args.model, models / MODELS[args.model][0])
    physical, local = selection(env)
    jobid = env.get("SLURM_JOB_ID", "local")
    env.update(
        APPTAINERENV_ASCEND_RT_VISIBLE_DEVICES=local,
        APPTAINERENV_FF_PHYSICAL=physical,
        APPTAINERENV_SLURM_JOB_ID=jobid,
        APPTAINERENV_OMP_NUM_THREADS=env.get("SLURM_CPUS_PER_TASK", "3"),
        APPTAINERENV_ASCEND_PROCESS_LOG_PATH=f"/tmp/ffn-{jobid}-{physical}-{os.getpid()}",
    )
    cmd += bind(Path("/usr/local/Ascend"), "/usr/local/Ascend")
    if Path("/etc/ascend_install.info").is_file():
        cmd += bind(Path("/etc/ascend_install.info"), "/etc/ascend_install.info")
    params = ["--model=" + args.model, "--show-target"]
    if args.action == "target":
        subprocess.run(
            [*cmd, *bind(models, "/models"), str(image), *params], env=env, check=True
        )
        return
    if not args.input or not args.out:
        raise ValueError("run requires --input and --out")
    if args.out.exists() or args.out.is_symlink():
        raise FileExistsError("Use a fresh output directory")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    output = args.out.parent.resolve() / args.out.name
    if not re.fullmatch("[A-Za-z0-9][A-Za-z0-9._-]*", output.name):
        raise ValueError("Choose a simple output directory name")
    with tempfile.TemporaryDirectory(prefix="ffn-") as d:
        job, chains = stage(args.input, Path(d))
        if any(
            e.get("proteinChain", {}).get("templatesPath") for e in job["sequences"]
        ):
            if not args.mmcif_dir or not args.mmcif_dir.is_dir():
                raise ValueError("Specify --mmcif-dir for template hits")
            cmd += bind(args.mmcif_dir, "/mmcif")
        params.extend(
            [
                "--run-after-target",
                "--job=/in/request.json",
                "--out=/out/" + output.name,
                "--engine=" + args.engine,
                "--seeds=" + args.seeds,
                "--samples=" + str(args.samples),
            ]
        )
        for flag in ("steps", "min_cycle", "max_cycle", "chunk", "batch"):
            value = getattr(args, flag)
            if value is not None:
                params.append("--" + flag.replace("_", "-") + "=" + str(value))
        if args.disable:
            params.append("--disable=" + args.disable)
        if args.full_ccd:
            params.append("--full-ccd")
        cmd += (
            bind(models, "/models")
            + bind(Path(d), "/in")
            + bind(output.parent, "/out", "rw")
        )
        if args.profile_diffusion or args.profile_trunk:
            # Only the entry point is instrumented. All operator modules come from the SIF.
            entry = Path(d) / "profile_entry.py"
            source = (HERE / "engine/run.py").read_text(encoding="utf-8")
            hook = "        def trunk(m, args, outputs):"
            if source.count(hook) != 1:
                raise ValueError("Unrecognized engine entry point")
            target = "pairformer_stack" if args.profile_trunk else "diffusion_module"
            entry.write_text(
                source.replace(
                    hook,
                    "        import device_window\n"
                    f"        device_window.timed_window(self.model.{target}, a.out, record, trunk={args.profile_trunk})\n"
                    + hook,
                ),
                encoding="utf-8",
            )
            cmd += bind(entry, "/opt/ff/run.py")
            cmd += bind(HERE / "tools/device_window.py", "/opt/ff/device_window.py")
        tic = time.perf_counter()
        subprocess.run([*cmd, str(image), *params], check=True, env=env)
        elapsed = time.perf_counter() - tic
    result = json.loads((output / "result.json").read_bytes())
    if (args.profile_diffusion or args.profile_trunk) and result.get("profile_steps") != [6, 7, 8, 9]:
        raise ValueError("Incomplete profiling window")
    selected = result["selected"]
    path = (output / selected["cif"]).resolve(strict=True)
    if not path.is_relative_to(output) or digest(path) != selected["sha256"]:
        raise ValueError("Selected structure failed integrity check")
    seeds = list(map(int, args.seeds.split(",")))
    expected = {(seed, i) for seed in seeds for i in range(args.samples)}
    if (
        len(result["candidates"]) != len(expected)
        or {(c["seed"], c["sample"]) for c in result["candidates"]} != expected
    ):
        raise ValueError("Incomplete result")
    if result["engine"] != args.engine or result["args"]["model"] != args.model:
        raise ValueError("Backend or model mismatch")
    if [p["seed"] for p in result["route"]["phases"]] != seeds:
        raise ValueError("Unexpected phase order")
    if result["isolated"] != (len(seeds) == 1):
        raise ValueError("Unexpected process mode")
    for phase in result["route"]["phases"]:
        config = result["args"]
        for name in ("steps", "min_cycle", "max_cycle", "batch", "chunk"):
            requested = getattr(args, name)
            if requested is not None and requested != config[name]:
                raise ValueError(f"Configuration mismatch for {name}")
        if not (
            phase["steps"] == config["steps"]
            and phase["samples"] == args.samples
            and config["min_cycle"] <= phase["passes"] <= config["max_cycle"]
            and phase["calls"]
            == config["steps"]
            * ((args.samples + config["batch"] - 1) // config["batch"])
        ):
            raise ValueError("Unexpected inference work for seed " + str(phase["seed"]))
    if args.tokens is not None and result["tokens"] != args.tokens:
        raise ValueError("Unexpected token count")
    for row in result["candidates"]:
        file = (output / row["cif"]).resolve(strict=True)
        if not file.is_relative_to(output) or digest(file) != row["sha256"]:
            raise ValueError("A candidate failed integrity checking")
    if selected != min(
        result["candidates"],
        key=lambda r: (-r["ranking_score"], r["seed"], r["sample"]),
    ):
        raise ValueError("Inconsistent top-ranked structure")
    receipt = dict(
        e2e_seconds=elapsed,
        image_sha256=digest(image),
        request_sha256=digest(args.input),
        weights_sha256=MODELS[args.model][1],
        result_sha256=digest(output / "result.json"),
    )
    if args.disable:
        if result.get("disabled") != sorted(set(args.disable.split(","))):
            raise ValueError("Disabled groups do not match request")
        receipt["disabled"] = result["disabled"]
    if args.profile_diffusion or args.profile_trunk:
        receipt["profile_phase"] = "trunk_block" if args.profile_trunk else "diffusion_step"
        receipt["profile_steps"] = result["profile_steps"]
        receipt["instrumented"] = True
        receipt["e2e_seconds_with_profiling"] = receipt.pop("e2e_seconds")
    with (output / "launch.json").open("x") as handle:
        json.dump(receipt, handle, allow_nan=False, indent=2)
    print(
        json.dumps(
            {
                "model": args.model,
                "engine": result["engine"],
                "tokens": result["tokens"],
                "candidates": len(result["candidates"]),
                "selected": str(path),
                "receipt": str(output / "result.json"),
            }
        )
    )


def main(argv=None, fixed=False):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=["info", "target", "check", "run"])
    p.add_argument("--image", default=os.getenv("FFN_IMAGE"))
    p.add_argument("--weights", default=os.getenv("FFN_WEIGHTS"))
    p.add_argument("--model", choices=MODELS, default="opendde_v2")
    p.add_argument("--engine", choices=["ascend", "framework"], default="ascend")
    p.add_argument("--input", type=Path)
    p.add_argument("--out", type=Path)
    p.add_argument(
        "--tokens", type=int, required=fixed, help="Expected token count before padding"
    )
    if fixed:
        p.set_defaults(seeds="101,102,103,104,105", samples=5)
    else:
        p.add_argument(
            "--seeds",
            default="101",
            help="Comma separated, unique unsigned integer seeds",
        )
        p.add_argument("--samples", type=int, default=5)
    for flag in ("min-cycle", "max-cycle", "steps", "chunk", "batch"):
        p.add_argument("--" + flag, type=int)
    p.add_argument(
        "--mmcif-dir", type=Path, help="Read-only local mmCIF library for templatesPath"
    )
    p.add_argument("--disable", default="", help="Comma separated optimization groups for ablation")
    p.add_argument("--full-ccd", action="store_true")
    profiles = p.add_mutually_exclusive_group()
    profiles.add_argument(
        "--profile-trunk",
        action="store_true",
        help="Collect CANN tasks for Pairformer blocks 6 through 9 of the first trunk pass.",
    )
    profiles.add_argument(
        "--profile-diffusion",
        action="store_true",
        help="Collect CANN device tasks for steps 6 through 9. Use a matching source checkout.",
    )
    a = p.parse_args(argv)
    if a.disable and (a.action != "run" or a.engine != "ascend"):
        p.error("--disable requires an Ascend run")
    if (a.profile_diffusion or a.profile_trunk) and (
        fixed
        or a.action != "run"
        or "," in a.seeds
        or (a.steps is not None and a.steps < 9)
        or (a.batch is not None and a.batch != a.samples)
    ):
        p.error(
            "Profiling requires one run, one seed, one sample batch and at least nine steps"
        )
    try:
        if a.action == "check":
            if not a.input:
                p.error("check requires --input")
            with tempfile.TemporaryDirectory() as d:
                job, chains = stage(a.input, Path(d))
                print(
                    json.dumps(
                        {
                            "name": job["name"],
                            "chains": list(chains),
                            "entities": [next(iter(e)) for e in job["sequences"]],
                        }
                    )
                )
        else:
            execute(a)
    except (ValueError, OSError, subprocess.CalledProcessError) as error:
        p.error(str(error))


if __name__ == "__main__":
    main()
