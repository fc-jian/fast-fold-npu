# Repeat the fixed evaluation

## Inputs

Use the [panel](README.md#inputs-and-methods) to identify the eight public structures. The original requests, cropped coordinates, alignments, outputs and weights are external. Matching a PDB identifier alone is insufficient to reproduce a crop or an alignment. Check the request and reference SHA-256 values against [runs.csv](data/runs.csv). Use the same request for all methods. For a new public study, record your own case definitions, crops and digests.

Review the [model terms](../docs/weights.md), configure one visible device and verify the image before timing. The archived 910c comparisons used the 0.6.0-dev3 SIF identified by `benchmark.measured_npu_image_sha256` in [release.json](../release.json). The v0.6.0 release has a separate file digest. For a new build, measure both methods again and record the new digest.

## One NPU run

From the project root, set `FFN_IMAGE`, `FFN_WEIGHTS`, `REQUEST` and `RUN` outside the checkout. The values below select the 483-token case under the optimized path. Use the actual unpadded token count for each request.

```bash
python3 -B tools/ffn.py check --input "$REQUEST"
python3 -B tools/ffn.py info
python3 -B tools/ffn.py target --model opendde_v2
python3 -B tools/ffn.py run --model opendde_v2 --engine ascend \
  --input "$REQUEST" --tokens 483 --out "$RUN/fast" \
  --min-cycle 10 --max-cycle 10 --steps 200 --seeds 101 --samples 5 --batch 5 --chunk 1024
```

- Keep both cycle bounds equal. Use 10 for `opendde_v2` and `protenix2` and 20 for `mol1`. Override the default Mol-1 step count with `--steps 200`.
- For the framework path use `--engine framework`. Use `--chunk 128` for OpenDDE v2 and Mol-1 and `--chunk 1024` for Protenix v2. The optimized panel uses 1,024 for all three.
- For a paired ablation, keep the optimized image, engine, inputs and flags. Add one option such as `--disable replay` and use a new output directory. Use [switches.csv](data/switches.csv) for model applicability. Run all eight cases even when only some shapes activate the path.
- Inspect `result.json`, `launch.json` and the process status. Check `isolated`, one phase with the requested work, five distinct candidate indices, validated CIF hashes, input features, device and ranking. Record `e2e_seconds` from the launcher. Exclude instrumentation runs and any failed or incomplete measurement.
- Use the original colabfold-cuda executable for the GPU control, the same raw request, identical passes, steps and seed, and five samples. Pin the [executable](../release.json) and [parameter manifests](data/runs.csv), check the actual device and record the full container wall time. The original CUDA release and its accepted input formats are separate dependencies.

## Score external predictions

Use an isolated Python environment with DockQ 2.1.3, Biopython and NumPy. Supply a JSON object for the single cropped complex, the corresponding reference mmCIF file and the prediction directory. The case object uses the following fields.

| Field | Value |
|---|---|
| `reference_sha256` | SHA-256 of the exact cropped file |
| `tokens` | Number of amino acid positions in this protein-only scoring panel |
| `chains` | Object keyed by reference chain ID. Each value has a `sequence` string. |
| `chain_map` | Bijection from output chain IDs to reference chain IDs |
| `antibody_chains`, `antigen_chains` | Two disjoint ordered lists covering every reference chain |

```bash
python3 -B benchmark/score.py "$CASE_JSON" "$REFERENCE_CIF" "$RUN/fast"
python3 -B benchmark/score.py "$CASE_JSON" "$REFERENCE_CIF" "$CUDA_OUTPUT" --cuda
```

The CUDA directory contains `fold_ranking_scores.csv` and `fold_sample0.cif` through `fold_sample4.cif`. Verify the CUDA work budget from its independent run record before scoring. The NPU scorer checks the work counts from `result.json`. It verifies chain labels, sequences, atom coordinate finiteness and candidate digests. The merged-partner evaluation is specific to protein complexes. The inference CLI also accepts [all-atom requests](../docs/inputs.md).

The analysis scripts select Top-1 by ranking score and Oracle by DockQ across five candidates for each model, case and method. The five candidates share an input and seed. Each input is one paired observation.

## Verify a switch comparison

Match the image, checkpoint, request and reference digests. Confirm the model, device, chunk, token count and sampling parameters. The reference has an empty `disabled` list. The comparison has one entry in that list. Check that the launcher completed, its result digest matches the receipt and both processes were uninstrumented. Run the scorer above for both directories.

The [switch table](data/ablations.csv) stores paired CIF matches as an integer. The following command uses the scorer’s file and candidate checks, including SHA-256 against each receipt. It prints the five-bit mask in decimal. A 1 bit means that the corresponding files are byte-identical at the same seed and sample index. A mismatch could reflect coordinates or other file content. The mask alone cannot measure the size of a structural change.

```bash
PYTHONPATH=benchmark python3 -B - "$RUN/fast" "$RUN/off" <<'PY'
from pathlib import Path
from score import candidates
import sys

on, off = (candidates(Path(d), False)[0] for d in sys.argv[1:])
print(sum(1 << a["sample"] for a, b in zip(on, off, strict=True)
          if a["sha256"] == b["sha256"]))
PY
```

Recompute elapsed time saved as disabled minus enabled. Compute both DockQ changes as enabled minus disabled. The published comparison uses the first measured all-on run for these differences. Two additional runs provide context for timing variability. They are separate observations at the same seed.

## Repeat both sides on one device

For the [nine new switches](paired.py), repeat both runs within a single allocation on the same physical device. Launch a fresh process into a fresh output directory for each side. Keep the same seed, five samples, pass count, step count, chunk, image, input and weights. Use `paired.order` to select the first side for each case.

```bash
PYTHONPATH=benchmark python3 -B -c "from paired import order; print(order('self-attention', 'protenix2', '9HO4'))"
```

`on` means all options enabled. `off` disables only the named switch. Confirm that the first process exited before the second started. Verify physical device identity, launch receipts and both results before counting the pair. If one side fails, keep the failure log and rerun both sides in the same order. Keep the first complete pair. Measure each process from launch through exit. Exclude the time between them.

In [paired.csv](data/paired.csv), each side has a five-bit CIF mask relative to the **primary all-on** run at that sample index. Calculate the two masks separately using the same procedure as above. Timing differences use only the two fresh runs in that pair. The [analysis](paired.py) checks the complete set, order, common digests, timing consistency, candidate selection and score ranges. It cannot recover device identifiers or original files from the anonymous table.

## Time the process boundary

The [observer](observe.py) timestamps a separate set of optimized runs. It runs the real Apptainer executable on the host, forwards output and records the first flushed `RESULT` line and process exit. From the project root on Linux, set up an observer for one fresh run using the same options as above.

```bash
observer_dir=$(mktemp -d)
install -m 700 benchmark/observe.py "$observer_dir/observe"
FFN_REAL_RUNTIME="${APPTAINER:-apptainer}" APPTAINER="$observer_dir/observe" \
  python3 -B tools/ffn.py run --model opendde_v2 --engine ascend \
  --input "$REQUEST" --out "$RUN/observed" --tokens 483 \
  --min-cycle 10 --max-cycle 10 --steps 200 \
  --seeds 101 --samples 5 --batch 5 --chunk 1024
```

The `PROCESS_TIMES` line reports seconds elapsed inside the observer. The launcher’s normal timer also covers the observer process itself. Keep both out of the main comparison. Check `validated_s` against `stage_s.validated` and copy `stage_s.ready` into `ready_s`. Join them to the corresponding input and runtime identities from the launch record and result. Run `python3 -B benchmark/observe.py` without arguments to check the [archived observations](data/startup.csv).

The estimate `before_entry_s` subtracts the SIF’s reported time through validation from the time to receipt of `RESULT`. It includes the final write of `result.json` and delivery of that line to the observer. `after_result_s` runs from receipt until stdout closes and the command returns. It includes runtime and container cleanup. These are host measurements. They cannot isolate driver costs.
