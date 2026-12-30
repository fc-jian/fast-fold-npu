# All-atom requests and external files

Use one native job object or a one-element JSON list per process. `tools/ffn.py check --input FILE` validates and stages host paths using only the standard library. The model's featurizer performs the remaining chemistry and template checks during inference. Use requests from trusted sources. A request can direct the launcher to read local files.

## Ready-to-run inputs

| Example | What it exercises | Extra files |
|---|---|---|
| [Protein](../examples/protein.json) | Single protein | None |
| [Mixed complex](../examples/complex.json) | Protein, DNA, RNA, ATP and magnesium | [Unpaired A3M](../examples/query.a3m) |
| [Linked complex](../examples/linked.json) | Paired proteins, RNA alignment, covalent bond between two NAG copies and a file-backed ligand | [A](../examples/pair-A.a3m), [B](../examples/pair-B.a3m), [RNA](../examples/rna.a3m), [MOL](../examples/ethanol.mol) |
| [Modification](../examples/modified.json) | Phosphoserine and a SMILES ligand | None |
| [Template](../examples/template.json) | Protein template hits | [Hit file](../examples/template.a3m) and local `1ubq.cif` |

The examples are small interface tests. Mixed chains trigger the complete component dictionary automatically. `--full-ccd` forces it for an ordinary protein as well.

### Image checks

Both v0.6.0 and the measured 0.6.0-dev3 image passed **seven requests per model at the full 1 × 5 budget**. Each used seed 101, 200 diffusion steps and 10, 10 or 20 total passes for OpenDDE v2, Protenix v2 and Mol-1. All 105 candidates retained the expected atom count. For a given model and sample index, the mixed complex produced identical CIF hashes and ranking scores with relative, absolute, gzip and inline alignments. These four requests retained 970 atoms and three alignment rows. The remaining requests covered the linked complex (331 atoms), the modified polymer (609 atoms) and a template with a nonempty atom mask.

All 105 candidate CIF files and ranking scores matched across the two images. On v0.6.0, the first OpenDDE v2 attempt with a compressed alignment timed out opening the device before inference. We retained the two completed checks and ran the remaining five requests in a fresh allocation.

The optional short test runs one pass, four steps and one sample. Both test modes check file handling and output integrity. The [performance panel](../benchmark/README.md) uses separate inputs and external references.

On a host with one allocated NPU, set the [image and checkpoint paths](../README.md#run-a-prediction). With a local `1ubq.cif` in `$TEMPLATES`, run from the project root. The [test script](../tests/check_image.py) requires a fresh output path and retains the logs.

```bash
python3 -B tests/check_image.py --model opendde_v2 --out "$RUN/input-checks" \
  --mmcif-dir "$TEMPLATES" --full
```

Use `--model protenix2` or `--model mol1` to check another model. Omit `--full` for the short test, or omit `--mmcif-dir` to skip the template case.

## External A3M

Resolve relative paths against the directory containing the input JSON. An absolute path can point outside the working tree. The host reads the specified UTF-8 plain or gzip file, places its content in the staged request, then binds the temporary directory read-only. There is no need to edit container paths.

```json
{
  "name": "local_alignment",
  "sequences": [
    {
      "proteinChain": {
        "id": ["A"],
        "sequence": "MQIFVKTLTGKTITLEVEPSDTIENVKAKIQDKEGIPPDQQRLIFAGKQLEDGRTLSDYNIQKESTLHLVLRLRGG",
        "unpairedMsaPath": "query.a3m"
      }
    }
  ]
}
```

- Use `unpairedMsaPath` or `unpairedMsa` for protein or RNA. Supply the matching query as the first row. Use `pairedMsaPath` or `pairedMsa` for protein pairs. Retain row correspondence between partners. Only one source per field is allowed.
- A native `msa.precomputed_msa_dir` can contain `non_pairing.a3m` and `pairing.a3m`. The directory is relative to the same request. DNA has no MSA input. The launcher performs no sequence database search or URL retrieval.
- For a template search that already ran, set `templatesPath` on the protein to a local `.hhr` or `.a3m` file. Supply a read-only directory of matching mmCIF files. For the included example, save [PDB 1UBQ](https://files.rcsb.org/download/1UBQ.cif) as `$TEMPLATES/1ubq.cif` before running.

```bash
python3 -B tools/ffn.py run --model opendde_v2 --input examples/template.json \
  --mmcif-dir "$TEMPLATES" --out "$RUN/template"
```

Check `result.json` for `input_msa_rows`, `msa` (per-chain SHA-256 of decoded alignment text), `input_atoms` and, for templates, `template_features` and `template_masks`. A populated `template_atom_mask` provides evidence that coordinates reached the model. Some processing steps can deduplicate or cap MSA rows.

## Entities and bonds

- Native keys are `proteinChain`, `dnaSequence`, `rnaSequence`, `ligand` and `ion`. The aliases `protein`, `dna` and `rna` are accepted. Use uppercase one-letter sequences. Give each copy a unique chain ID, or let the launcher assign one. `count` must match the ID list.
- For a ligand, use one of `ccdCodes`, `smiles` or the native `ligand` string. Native forms include `CCD_ATP`, `CCO` and `FILE_ethanol.mol`. File-backed ligands are copied into the temporary input directory. For an ion supply `ion`, for example `MG`.
- Polymer modifications accept CCD IDs with or without the `CCD_` prefix. Use one-based sequence positions. The launcher converts `bondedAtomPairs` endpoints of the form `[chain, position, atom]` into entity and copy numbers. Native `covalent_bonds` are also passed through.
- AF3-style aliases are a convenience subset. Inline template objects and `userCCD` definitions are unsupported. Supply local hits or a ligand file instead. Specify seeds on the CLI. The default is one seed, 101, with five samples.

## Output and failures

Each run requires a fresh output directory. The runtime writes all candidates and checks the output chain composition. The host verifies every CIF digest and the exact seed/sample set. Read `selected.cif` relative to the directory containing `result.json`. `launch.json` is written after verification and records the SIF, request, checkpoint and result digests. Keep failed outputs separate and rerun in a new directory after resolving the reported issue.
