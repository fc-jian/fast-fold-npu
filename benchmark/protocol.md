# Repeat the fixed evaluation

## Inputs

Use the [panel](README.md#inputs-and-methods) to identify the eight public structures. The original requests, cropped coordinates, alignments, outputs and weights are external. Matching a PDB identifier alone is insufficient to reproduce a crop or an alignment. Check the request and reference SHA-256 values against [runs.csv](data/runs.csv). Use the same request for all methods. For a new public study, record your own case definitions, crops and digests.

Review the [model terms](../docs/weights.md), configure one visible device and verify the image before timing. The optimized measurements use the exact SIF named by [release.json](../release.json). The historical Raw control has its own digest. To compare framework and optimized execution inside a new build, measure both again and record the new digest.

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
