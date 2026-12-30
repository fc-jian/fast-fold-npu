# Single-switch results

Every row uses the eight [fixed cases](README.md#inputs-and-methods), one seed and five candidates per case. The reference is the same optimized image with all switches enabled. The off run disables only the switch in the first column. A switch can affect its downstream fusions. Some paths run only at certain lengths.

Seconds saved are mean off time minus mean on time. Speedup divides total off time by total on time. Stage refers to the timer most closely associated with the switch. Startup uses time to readiness. The memory policy affects several stages and shutdown, so its process timer covers the full run. DockQ changes are on minus off. Positive changes favor the full image. The last two columns give each case and signed change where enabling the switch reduces DockQ by more than 0.05.

**F / S** counts cases in which the all-on stage was faster or slower than the off run in all three measurements. The other cases overlap the observed range. **Scores / CIFs** counts exact matches among 40 candidates at the same sample indices. The first count requires identical ranking score and DockQ. The second requires identical SHA-256 of the CIF files. We checked the external files separately. Bit i of `cif_match_mask` records a match at sample i (0–4). A value of 31 means all five files matched.

Case order, process startup and host load can mask small effects. The table uses the first successful off run for each case. See [repeatability](README.md#cold-start-repeatability) for the all-on timing ranges. Do not sum these differences or interpret small changes as a stable latency ranking.

[Measured rows](data/ablations.csv) · [Switch definitions](data/switches.csv) · [All-on runs](data/runs.csv) · [Recompute](ablation.py)

![For each model and input length, the plot marks stage times faster or slower in all three all-on runs and flags individual DockQ losses above 0.05.](figures/switches.png)

[Vector PDF](figures/switches.pdf) · [OpenDDE v2](#opendde-v2) · [Protenix v2](#protenix-v2) · [Mol-1](#mol-1)

Rows within a section are sorted by the largest mean time saving across the applicable models. A marker describes relative timing, even when the kernel was inactive or the absolute difference is tiny. The circles around individual markers refer to the disabled control for that row. See [the main results](README.md#paired-dockq) for comparisons with Raw and A100.

In 818 of 1,000 comparisons, all three enabled times beat the disabled time for the named stage. In 34, all three took longer. The remaining 148 disabled times fell within the observed range. These counts include inactive paths and timing variation.

Across 5,000 candidate pairs, 4,121 matched on both scores and 4,121 had byte-identical CIFs. In 97 of 125 model and switch combinations, both checks passed for all 40 candidates.

## OpenDDE v2

| Disabled | Stage | E2E s saved | Speedup | Stage s saved | F / S | Scores / CIFs | Δ Top-1 | Δ Oracle | Top-1 losses | Oracle losses |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|---|
| `output-gap` | trunk | -0.29 | 0.996× | +0.32 | 5 / 1 | 40 / 40 | 0.0000 | 0.0000 | — | — |
| `update-norm` | diffusion | +0.12 | 1.002× | -0.00 | 4 / 1 | 40 / 40 | 0.0000 | 0.0000 | — | — |
| `split-proj` | diffusion | +0.43 | 1.006× | +0.56 | 8 / 0 | 35 / 35 | +0.0009 | +0.0009 | — | — |
| `template-proj` | trunk | +0.06 | 1.001× | -0.01 | 0 / 2 | 40 / 40 | 0.0000 | 0.0000 | — | — |
| `bias-norm` | trunk | +0.62 | 1.009× | +0.60 | 8 / 0 | 40 / 40 | 0.0000 | 0.0000 | — | — |
| `bias-attention` | trunk | +8.33 | 1.121× | +8.34 | 7 / 0 | 5 / 5 | +0.0520 | +0.0037 | — | — |
| `diffusion-heads` | diffusion | -0.01 | 1.000× | +0.26 | 7 / 0 | 40 / 40 | 0.0000 | 0.0000 | — | — |
| `gate-project` | trunk | +1.37 | 1.020× | +1.47 | 7 / 0 | 40 / 40 | 0.0000 | 0.0000 | — | — |
| `ordered-projection` | trunk | +1.81 | 1.026× | +1.99 | 5 / 0 | 40 / 40 | 0.0000 | 0.0000 | — | — |
| `attention-pipeline` | trunk | +2.88 | 1.042× | +2.35 | 7 / 0 | 40 / 40 | 0.0000 | 0.0000 | — | — |
| `norm-project` | trunk | +0.59 | 1.009× | +0.44 | 6 / 0 | 40 / 40 | 0.0000 | 0.0000 | — | — |
| `replay` | diffusion | -0.09 | 0.999× | +0.30 | 7 / 1 | 40 / 40 | 0.0000 | 0.0000 | — | — |
| `atom-cache` | diffusion | +1.21 | 1.018× | +1.54 | 8 / 0 | 40 / 40 | 0.0000 | 0.0000 | — | — |
| `segment` | diffusion | +1.43 | 1.021× | +1.19 | 8 / 0 | 40 / 40 | 0.0000 | 0.0000 | — | — |
| `time-share` | diffusion | +3.01 | 1.044× | +2.64 | 8 / 0 | 0 / 0 | -0.0008 | +0.0010 | — | — |
| `weights` | startup | +6.41 | 1.093× | +6.14 | 8 / 0 | 40 / 40 | 0.0000 | 0.0000 | — | — |
| `attention-tiles` | trunk | +0.94 | 1.014× | +0.93 | 6 / 2 | 40 / 40 | 0.0000 | 0.0000 | — | — |
| `crop-tiles` | trunk | -0.30 | 0.996× | +0.21 | 6 / 0 | 40 / 40 | 0.0000 | 0.0000 | — | — |
| `attention-round` | trunk | -0.24 | 0.997× | -0.02 | 0 / 1 | 0 / 0 | -0.0072 | +0.0076 | — | — |
| `template-mask` | trunk | +0.69 | 1.010× | +0.60 | 8 / 0 | 40 / 40 | 0.0000 | 0.0000 | — | — |
| `msa-transition` | trunk | +0.23 | 1.003× | +0.11 | 6 / 0 | 40 / 40 | 0.0000 | 0.0000 | — | — |
| `msa-weight` | trunk | -0.19 | 0.997× | -0.03 | 0 / 2 | 40 / 40 | 0.0000 | 0.0000 | — | — |
| `memory` | process | +1.43 | 1.021× | +1.43 | 6 / 0 | 40 / 40 | 0.0000 | 0.0000 | — | — |
| `batch-dot` | trunk | +2.75 | 1.040× | +2.26 | 7 / 0 | 40 / 40 | 0.0000 | 0.0000 | — | — |
| `direct-down` | trunk | +0.64 | 1.009× | +0.28 | 4 / 1 | 40 / 40 | 0.0000 | 0.0000 | — | — |
| `aux-pair` | trunk | +0.70 | 1.010× | +0.30 | 7 / 1 | 40 / 40 | 0.0000 | 0.0000 | — | — |
| `project-add` | trunk | +1.76 | 1.025× | +1.78 | 7 / 0 | 40 / 40 | 0.0000 | 0.0000 | — | — |
| `output-proj` | trunk | +1.88 | 1.027× | +1.35 | 7 / 0 | 40 / 40 | 0.0000 | 0.0000 | — | — |
| `pair-proj` | trunk | +3.54 | 1.051× | +2.92 | 8 / 0 | 40 / 40 | 0.0000 | 0.0000 | — | — |
| `crop-norm` | trunk | +0.84 | 1.012× | +0.77 | 7 / 0 | 20 / 20 | -0.0047 | +0.0003 | — | — |
| `head-layout` | trunk | +9.58 | 1.139× | +8.91 | 8 / 0 | 5 / 5 | +0.0520 | +0.0037 | — | — |
| `transition-proj` | trunk | +2.02 | 1.029× | +1.52 | 8 / 0 | 40 / 40 | 0.0000 | 0.0000 | — | — |
| `imports` | startup | +8.23 | 1.119× | +8.18 | 8 / 0 | 40 / 40 | 0.0000 | 0.0000 | — | — |
| `scale-add` | diffusion | +0.21 | 1.003× | +0.22 | 8 / 0 | 40 / 40 | 0.0000 | 0.0000 | — | — |
| `strided-gate` | diffusion | +0.22 | 1.003× | +0.40 | 8 / 0 | 40 / 40 | 0.0000 | 0.0000 | — | — |
| `condition` | diffusion | +1.07 | 1.016× | +0.80 | 8 / 0 | 30 / 30 | -0.0003 | -0.0001 | — | — |
| `windows` | diffusion | -0.02 | 1.000× | +0.15 | 8 / 0 | 40 / 40 | 0.0000 | 0.0000 | — | — |
| `diffusion-layout` | diffusion | +0.90 | 1.013× | +0.57 | 4 / 1 | 30 / 30 | -0.0038 | -0.0001 | — | — |
| `diffusion-proj` | diffusion | +0.72 | 1.010× | +0.13 | 8 / 0 | 40 / 40 | 0.0000 | 0.0000 | — | — |
| `diffusion-fa` | diffusion | +2.04 | 1.030× | +2.01 | 8 / 0 | 0 / 0 | -0.0016 | +0.0021 | — | — |

## Protenix v2

| Disabled | Stage | E2E s saved | Speedup | Stage s saved | F / S | Scores / CIFs | Δ Top-1 | Δ Oracle | Top-1 losses | Oracle losses |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|---|
| `output-gap` | trunk | +0.26 | 1.006× | +0.13 | 3 / 0 | 40 / 40 | 0.0000 | 0.0000 | — | — |
| `update-norm` | diffusion | +0.76 | 1.018× | +0.22 | 8 / 0 | 40 / 40 | 0.0000 | 0.0000 | — | — |
| `split-proj` | diffusion | +0.96 | 1.023× | +0.25 | 8 / 0 | 26 / 26 | 0.0000 | 0.0000 | — | — |
| `template-proj` | trunk | +0.92 | 1.022× | -0.01 | 2 / 3 | 40 / 40 | 0.0000 | 0.0000 | — | — |
| `bias-norm` | trunk | +0.31 | 1.007× | +0.20 | 6 / 1 | 40 / 40 | 0.0000 | 0.0000 | — | — |
| `bias-attention` | trunk | +4.47 | 1.108× | +3.67 | 7 / 0 | 5 / 5 | -0.0008 | -0.0008 | — | 9P4F (-0.0762) |
| `diffusion-attention` | diffusion | +0.95 | 1.023× | +0.36 | 8 / 0 | 0 / 0 | 0.0000 | 0.0000 | — | — |
| `gate-project` | trunk | +0.59 | 1.014× | +0.30 | 5 / 0 | 40 / 40 | 0.0000 | 0.0000 | — | — |
| `attention-pipeline` | trunk | +1.63 | 1.039× | +1.19 | 7 / 0 | 40 / 40 | 0.0000 | 0.0000 | — | — |
| `norm-project` | trunk | +1.03 | 1.025× | +0.31 | 6 / 1 | 40 / 40 | 0.0000 | 0.0000 | — | — |
| `replay` | diffusion | +2.65 | 1.064× | +1.96 | 8 / 0 | 40 / 40 | 0.0000 | 0.0000 | — | — |
| `atom-cache` | diffusion | +2.44 | 1.059× | +1.44 | 8 / 0 | 40 / 40 | 0.0000 | 0.0000 | — | — |
| `segment` | diffusion | +1.86 | 1.045× | +1.13 | 8 / 0 | 40 / 40 | 0.0000 | 0.0000 | — | — |
| `time-share` | diffusion | +2.63 | 1.064× | +1.83 | 8 / 0 | 0 / 0 | 0.0000 | -0.0001 | — | — |
| `weights` | startup | +3.57 | 1.086× | +3.12 | 8 / 0 | 40 / 40 | 0.0000 | 0.0000 | — | — |
| `attention-tiles` | trunk | +1.84 | 1.044× | +0.51 | 5 / 1 | 40 / 40 | 0.0000 | 0.0000 | — | — |
| `crop-tiles` | trunk | +0.30 | 1.007× | +0.14 | 5 / 0 | 40 / 40 | 0.0000 | 0.0000 | — | — |
| `attention-round` | trunk | +0.43 | 1.010× | -0.00 | 1 / 1 | 0 / 0 | -0.0003 | -0.0019 | — | 9P4F (-0.0842) |
| `msa-transition` | trunk | +0.90 | 1.022× | +0.75 | 8 / 0 | 40 / 40 | 0.0000 | 0.0000 | — | — |
| `msa-weight` | trunk | +0.64 | 1.016× | +0.04 | 3 / 0 | 40 / 40 | 0.0000 | 0.0000 | — | — |
| `memory` | process | +1.43 | 1.035× | +1.43 | 5 / 1 | 40 / 40 | 0.0000 | 0.0000 | — | — |
| `batch-dot` | trunk | +0.99 | 1.024× | +0.59 | 7 / 1 | 40 / 40 | 0.0000 | 0.0000 | — | — |
| `direct-down` | trunk | +1.34 | 1.033× | +0.13 | 4 / 0 | 40 / 40 | 0.0000 | 0.0000 | — | — |
| `project-down` | trunk | +0.67 | 1.016× | +0.20 | 6 / 0 | 40 / 40 | 0.0000 | 0.0000 | — | — |
| `aux-pair` | trunk | +0.76 | 1.018× | +0.17 | 6 / 0 | 40 / 40 | 0.0000 | 0.0000 | — | — |
| `project-add` | trunk | +1.04 | 1.025× | +0.67 | 7 / 0 | 40 / 40 | 0.0000 | 0.0000 | — | — |
| `output-proj` | trunk | +1.44 | 1.035× | +0.83 | 7 / 0 | 40 / 40 | 0.0000 | 0.0000 | — | — |
| `pair-proj` | trunk | +2.61 | 1.063× | +1.79 | 8 / 0 | 40 / 40 | 0.0000 | 0.0000 | — | — |
| `crop-norm` | trunk | +1.05 | 1.025× | +0.44 | 7 / 0 | 30 / 30 | +0.0013 | +0.0013 | — | — |
| `head-layout` | trunk | +5.27 | 1.127× | +4.62 | 8 / 0 | 5 / 5 | -0.0008 | -0.0008 | — | 9P4F (-0.0762) |
| `transition-proj` | trunk | +1.73 | 1.042× | +1.08 | 8 / 0 | 40 / 40 | 0.0000 | 0.0000 | — | — |
| `imports` | startup | +8.04 | 1.194× | +7.55 | 8 / 0 | 40 / 40 | 0.0000 | 0.0000 | — | — |
| `scale-add` | diffusion | +0.97 | 1.024× | +0.29 | 8 / 0 | 40 / 40 | 0.0000 | 0.0000 | — | — |
| `strided-gate` | diffusion | +1.09 | 1.026× | +0.09 | 6 / 0 | 40 / 40 | 0.0000 | 0.0000 | — | — |
| `condition` | diffusion | +0.90 | 1.022× | +0.74 | 8 / 0 | 5 / 5 | 0.0000 | -0.0001 | — | — |
| `windows` | diffusion | +0.57 | 1.014× | +0.22 | 7 / 0 | 40 / 40 | 0.0000 | 0.0000 | — | — |
| `diffusion-proj` | diffusion | +1.19 | 1.029× | +0.06 | 3 / 0 | 40 / 40 | 0.0000 | 0.0000 | — | — |
| `diffusion-fa` | diffusion | +1.69 | 1.041× | +1.22 | 8 / 0 | 0 / 0 | 0.0000 | 0.0000 | — | — |
| `diffusion-half` | diffusion | +9.96 | 1.241× | +9.11 | 8 / 0 | 0 / 0 | 0.0000 | 0.0000 | — | — |
| `residual-rows` | trunk | +0.13 | 1.003× | +0.41 | 7 / 0 | 40 / 40 | 0.0000 | 0.0000 | — | — |
| `residual-norm` | trunk | +0.16 | 1.004× | +0.13 | 6 / 0 | 40 / 40 | 0.0000 | 0.0000 | — | — |
| `residual-bias` | trunk | +0.21 | 1.005× | +0.06 | 4 / 0 | 40 / 40 | 0.0000 | 0.0000 | — | — |
| `wide-gate` | diffusion | -0.28 | 0.993× | +0.12 | 7 / 0 | 40 / 40 | 0.0000 | 0.0000 | — | — |

## Mol-1

| Disabled | Stage | E2E s saved | Speedup | Stage s saved | F / S | Scores / CIFs | Δ Top-1 | Δ Oracle | Top-1 losses | Oracle losses |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|---|
| `output-gap` | trunk | +0.63 | 1.008× | +0.57 | 5 / 2 | 40 / 40 | 0.0000 | 0.0000 | — | — |
| `update-norm` | diffusion | +0.20 | 1.003× | +0.10 | 6 / 0 | 40 / 40 | 0.0000 | 0.0000 | — | — |
| `split-proj` | diffusion | +0.67 | 1.009× | +0.18 | 7 / 0 | 0 / 0 | -0.0001 | -0.0006 | — | — |
| `template-proj` | trunk | +0.51 | 1.007× | +0.10 | 4 / 2 | 40 / 40 | 0.0000 | 0.0000 | — | — |
| `bias-norm` | trunk | +1.50 | 1.020× | +0.92 | 8 / 0 | 40 / 40 | 0.0000 | 0.0000 | — | — |
| `bias-attention` | trunk | +9.38 | 1.124× | +8.33 | 7 / 0 | 5 / 5 | +0.0177 | +0.0284 | — | 10FJ (-0.1485) |
| `diffusion-attention` | diffusion | +1.00 | 1.013× | +0.39 | 7 / 0 | 0 / 0 | +0.0006 | -0.0026 | — | — |
| `gate-project` | trunk | +1.54 | 1.020× | +0.98 | 7 / 0 | 40 / 40 | 0.0000 | 0.0000 | — | — |
| `attention-pipeline` | trunk | +3.56 | 1.047× | +2.65 | 7 / 0 | 40 / 40 | 0.0000 | 0.0000 | — | — |
| `norm-project` | trunk | +1.77 | 1.023× | +1.10 | 7 / 0 | 40 / 40 | 0.0000 | 0.0000 | — | — |
| `replay` | diffusion | +2.39 | 1.032× | +1.87 | 8 / 0 | 40 / 40 | 0.0000 | 0.0000 | — | — |
| `atom-cache` | diffusion | +2.70 | 1.036× | +1.44 | 8 / 0 | 40 / 40 | 0.0000 | 0.0000 | — | — |
| `segment` | diffusion | +1.77 | 1.023× | +1.09 | 8 / 0 | 40 / 40 | 0.0000 | 0.0000 | — | — |
| `time-share` | diffusion | +2.98 | 1.039× | +2.07 | 8 / 0 | 0 / 0 | -0.0019 | -0.0016 | — | — |
| `weights` | startup | +4.41 | 1.058× | +4.04 | 8 / 0 | 40 / 40 | 0.0000 | 0.0000 | — | — |
| `attention-tiles` | trunk | +1.89 | 1.025× | +1.12 | 7 / 0 | 40 / 40 | 0.0000 | 0.0000 | — | — |
| `head-strip` | trunk | +1.29 | 1.017× | +0.52 | 4 / 2 | 40 / 40 | 0.0000 | 0.0000 | — | — |
| `crop-tiles` | trunk | +0.57 | 1.008× | +0.40 | 7 / 0 | 40 / 40 | 0.0000 | 0.0000 | — | — |
| `attention-round` | trunk | +0.78 | 1.010× | -0.01 | 2 / 3 | 0 / 0 | +0.0569 | +0.1078 | 10ND (-0.3000) | — |
| `msa-transition` | trunk | +1.68 | 1.022× | +1.13 | 8 / 0 | 40 / 40 | 0.0000 | 0.0000 | — | — |
| `msa-weight` | trunk | +1.41 | 1.019× | +0.50 | 8 / 0 | 40 / 40 | 0.0000 | 0.0000 | — | — |
| `memory` | process | +2.56 | 1.034× | +2.56 | 5 / 0 | 40 / 40 | 0.0000 | 0.0000 | — | — |
| `batch-dot` | trunk | +3.01 | 1.040× | +2.19 | 7 / 0 | 40 / 40 | 0.0000 | 0.0000 | — | — |
| `direct-down` | trunk | +1.18 | 1.016× | +0.38 | 4 / 2 | 40 / 40 | 0.0000 | 0.0000 | — | — |
| `aux-pair` | trunk | +0.46 | 1.006× | +0.23 | 6 / 1 | 40 / 40 | 0.0000 | 0.0000 | — | — |
| `project-add` | trunk | +2.59 | 1.034× | +1.89 | 7 / 0 | 40 / 40 | 0.0000 | 0.0000 | — | — |
| `output-proj` | trunk | +2.51 | 1.033× | +2.45 | 8 / 0 | 40 / 40 | 0.0000 | 0.0000 | — | — |
| `pair-proj` | trunk | +5.37 | 1.071× | +4.68 | 8 / 0 | 40 / 40 | 0.0000 | 0.0000 | — | — |
| `crop-norm` | trunk | +1.95 | 1.026× | +1.26 | 8 / 0 | 30 / 30 | +0.0939 | +0.0776 | — | — |
| `head-layout` | trunk | +11.83 | 1.156× | +11.14 | 8 / 0 | 5 / 5 | +0.0177 | +0.0284 | — | 10FJ (-0.1485) |
| `transition-proj` | trunk | +2.45 | 1.032× | +2.07 | 8 / 0 | 40 / 40 | 0.0000 | 0.0000 | — | — |
| `imports` | startup | +8.50 | 1.112× | +7.62 | 8 / 0 | 40 / 40 | 0.0000 | 0.0000 | — | — |
| `scale-add` | diffusion | +1.22 | 1.016× | +0.30 | 7 / 0 | 40 / 40 | 0.0000 | 0.0000 | — | — |
| `strided-gate` | diffusion | +1.39 | 1.018× | +0.17 | 5 / 0 | 40 / 40 | 0.0000 | 0.0000 | — | — |
| `condition` | diffusion | +1.38 | 1.018× | +0.79 | 8 / 0 | 5 / 5 | -0.0001 | -0.0017 | — | — |
| `windows` | diffusion | +1.21 | 1.016× | +0.23 | 7 / 0 | 40 / 40 | 0.0000 | 0.0000 | — | — |
| `shared-pair` | diffusion | +0.73 | 1.010× | +0.25 | 7 / 0 | 40 / 40 | 0.0000 | 0.0000 | — | — |
| `diffusion-proj` | diffusion | +0.89 | 1.012× | +0.08 | 4 / 0 | 40 / 40 | 0.0000 | 0.0000 | — | — |
| `diffusion-fa` | diffusion | +2.25 | 1.030× | +1.59 | 8 / 0 | 0 / 0 | -0.0030 | -0.0023 | — | — |
| `residual-rows` | trunk | +1.71 | 1.023× | +1.29 | 8 / 0 | 40 / 40 | 0.0000 | 0.0000 | — | — |
| `residual-norm` | trunk | +0.45 | 1.006× | +0.27 | 7 / 0 | 40 / 40 | 0.0000 | 0.0000 | — | — |
| `residual-bias` | trunk | +0.28 | 1.004× | +0.21 | 6 / 0 | 40 / 40 | 0.0000 | 0.0000 | — | — |
