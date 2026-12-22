# The baselines of the paper

Their code and weights belong to their authors, so they are not copied here. These are the versions and settings we used.
Every method got the same 1 mm scans and the same brain mask, and every output was put back on the scan's own 1 mm grid,
set to zero outside the mask, before it was scored with the scripts in [`evaluation/`](evaluation).

| Method | Code | Version | Weights | Harmonized to |
|---|---|---|---|---|
| Histogram matching | 1001 quantiles, piecewise linear, inside the brain | | | one NYU scan |
| STGAN | [USC-IGC/style_transfer_harmonization](https://github.com/USC-IGC/style_transfer_harmonization) | `a623dea` | released, and retrained | the same NYU scan |
| IGUANe | [RocaVincent/iguane_harmonization](https://github.com/RocaVincent/iguane_harmonization) | `0bac890` | released, and retrained | SALD (released), NYU (retrained) |
| HACA3 | [lianruizuo/haca3](https://github.com/lianruizuo/haca3) | `a1e0bd8` | released | the same NYU scan |
| Hache et al. | [barna-hache/PatchLevelDiffusionMRIHarmonization](https://github.com/barna-hache/PatchLevelDiffusionMRIHarmonization) | `6d1d21e` | released | AIBL, their default |

The NYU scan is NYU_50976, the training scan with the median brain volume.

**Preprocessing**, as each paper describes it. N4 is SimpleITK's, inside the brain mask; FLIRT is FSL's.

| Method | Bias correction | Registration | Grid |
|---|---|---|---|
| STGAN | none | 9 degrees of freedom to ICBM 2009a | 256 x 256 x 256 |
| IGUANe | N4 | 6 degrees of freedom to MNI152, median of the brain set to 1 | 160 x 192 x 160 |
| HACA3 | N4 | 6 degrees of freedom to MNI152, whole head | 192 x 224 x 192 |
| Hache et al. | N4 | 12 degrees of freedom to MNI152 | 160 x 192 x 160 |

The way back undoes the crop and the registration (trilinear). The *identity* rows of the paper send a method's inputs
through this way back without harmonizing them.

**Retraining**, on the 870 training scans of [`data/abide_splits.csv`](data/abide_splits.csv) with the authors' scripts:

- STGAN: the command of their README (cycle weight 100, 200,000 iterations, batch size 4), final averaged weights.
- IGUANe: NYU as the reference and the other 16 sites as sources, 100 epochs of 200 steps. The epoch is chosen every five
  epochs with their age and sex predictors on the validation scans; epoch 70 was kept. The 20 scans whose brain exceeds
  their fixed training shape are left out of its training only.

HACA3 needs several contrasts of each person to train and ABIDE has only T1. Hache et al. run with their defaults:
27 overlapping patches a scan, 50 DDIM steps, guidance 0.6.
