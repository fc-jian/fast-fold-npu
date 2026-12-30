# Working with Fast Fold NPU

Start with [release.json](release.json) for supported names, image identity and budgets. This checkout holds no trained model parameters. Keep jobs, structures, model assets and credentials outside it.

Initialize the pinned operator source with `git submodule update --init --recursive`. Keep Ascend C and its bindings in [fast-fold-ascend-ops](third_party/fast-fold-ascend-ops). Put model selection and fallbacks in `engine/`. When changing the dependency, update the gitlink and `native.revision` together, then rebuild and test the SIF.

## Minimal checks

```bash
python3 -B -m unittest discover -s tests -v
python3 -B tools/ffn.py check --input examples/complex.json
```

These use only the Python standard library. The host CLI needs Python 3.11 or later. Only run trusted requests because the launcher reads external paths supplied in the input.

## Inference

1. [Pull the v0.6.0 image](docs/registry.md) or [build it locally](docs/build.md). Verify the digest shipped with that build. Read [the model terms and installation instructions](docs/weights.md). Use an authorized checkpoint. For restricted weights use the existing local file only.
2. Verify the SIF hash and run `python3 -B tools/ffn.py info`. Run `target` in a single-device allocation. The actual run repeats the device test.
3. Use a new output path. Run `python3 -B tools/ffn.py run --model opendde_v2 --input examples/complex.json --out "$RUN/first"`. Never overwrite or reuse results. Inspect the exit code before opening `launch.json`.
4. Read `result.json` and resolve `selected.cif` relative to that result directory. Check `engine`, `isolated`, `route.phases`, `input_atoms`, `input_msa_rows`, `msa` and any template masks. Keep the original JSON, file-backed ligands, alignments and structures private.

Use [the image tests](docs/inputs.md#image-checks) after changing the input adapters or SIF. The short test checks one candidate at four steps. Use `--full` for the fixed 1 × 5 budget.

## Benchmarks

The release smoke tests and [24 release reruns](benchmark/data/release.csv) use v0.6.0. The original fixed panel and ablations use 0.6.0-dev3. Keep their hashes separate.

Run `python3 -B benchmark/analyze.py` to verify the 72 timings and 360 scores. Run `python3 -B benchmark/repeatability.py` to validate the 48 additional timing runs. Use `python3 -B benchmark/compare.py` to check matched inputs against v0.5.0. Run `python3 -B benchmark/ablation.py` for all 149 model and switch combinations. Add `--cases` for 1,192 individual comparisons. Each uses a single disabled switch against the same image with all switches on. Run `python3 -B benchmark/observe.py` without arguments for the separate startup and exit measurements. Run `python3 -B benchmark/paired.py` to check 192 additional same-device pairs for the nine new switches. Time saved is off minus on. DockQ change is on minus off. Follow the [fixed protocol](benchmark/README.md) for any new runs. Specify both cycle bounds, count the first pass and explicitly set 200 diffusion steps for all models. The default Mol-1 run uses 144 steps. Keep device traces and raw result files outside Git.
