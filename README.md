# ARGENT

Anatomy and Rank Guided GENeration for a Target site

Every MRI scanner leaves its own look on a scan. ARGENT makes T1-weighted brain scans from different scanners look as if
they came from one site. It does not edit the scan. It draws a new one from pure noise, guided by where the tissues lie and
by which voxels are darker than their neighbours, so the scan's own intensities never reach the generator.

[Demo](https://huggingface.co/spaces/muqsitamir/argent) · [Weights](https://huggingface.co/muqsitamir/argent) · Paper: to follow

![One person on four scanners, before and after ARGENT](assets/one_person_four_scanners.png)

*One person scanned on four scanners (ON-Harmony). Top: the original scans. Bottom: ARGENT, in the style of NYU, the
largest site of ABIDE I.*

## Harmonize a scan

You need a GPU with about 10 GB of memory, best one that supports bfloat16, and [FastSurfer](https://github.com/Deep-MI/FastSurfer).

```bash
pip install -r requirements.txt
run_fastsurfer.sh --t1 scan.nii.gz --sid scan --sd segmentations --seg_only
python run_argent.py --t1 scan.nii.gz --seg segmentations/scan/mri/aparc.DKTatlas+aseg.deep.mgz --out argent.nii.gz
```

The output is the brain at 1 mm in the scan's own space. The weights and NVIDIA's autoencoder are downloaded the first time.
Give each scan of a study its own `--seed`; for many scans use `prepare.py` and `generate.py` below.

## How it works

| Input of the generator | Resolution | Made from |
|---|---|---|
| Tissue maps: the share of ten classes in every block | 2 mm | FastSurfer's segmentation |
| Local rank: the share of a voxel's 124 neighbours that are darker than it | 1 mm | the T1 scan |
| Gaussian noise | 4 mm latent | the seed |
| Target site | | a label |

A 3D U-Net (41.6 M parameters) turns the noise into a latent in 20 steps of flow matching. The frozen autoencoder
[NV-Generate-MR](https://huggingface.co/nvidia/NV-Generate-MR) decodes it to an image.

## Results

On 109 held-out ABIDE I scans from 17 sites. Site accuracy is how often a network trained on a method's outputs still names
the site (balanced accuracy, chance 0.06, lower is better). Dice and volume change compare
[AssemblyNet](https://github.com/volBrain-net/AssemblyNet)'s segmentation of the output with that of the original, over the
90 scans from outside NYU.

| | Site, 2 mm | Site, 1 mm texture | Structure Dice | Volume change |
|---|---|---|---|---|
| Original scans | 0.990 | 0.988 | | |
| IGUANe, retrained | 0.684 | 0.943 | 0.915 | 2.8% |
| HACA3 | 0.673 | 0.785 | 0.903 | 3.5% |
| Hache et al. | 0.706 | 0.896 | 0.889 | 3.7% |
| **ARGENT** | 0.657 | 0.703 | 0.902 | 2.9% |
| Brain mask alone | 0.592 | | | |

At 2 mm ARGENT cannot be told apart from the other three. On the 1 mm texture it is clearly below retrained IGUANe and
Hache et al.; the comparison with HACA3 is inconclusive.

## Train and evaluate

**1. Data.** Download [ABIDE I](https://fcon_1000.projects.nitrc.org/indi/abide/abide_I.html) and add a column `t1`, the path
of each raw scan, to [`data/abide_splits.csv`](data/abide_splits.csv). It lists the paper's 870 training, 110 validation and
109 test scans; the 23 scans left out are in [`data/abide_excluded.csv`](data/abide_excluded.csv). Your own data needs the
same columns: `subject_id`, `site`, `split`, `t1`.

```bash
python prepare.py scans --table scans.csv --data data
# segment every data/scan/<id>.nii.gz with FastSurfer (the command is at the top of prepare.py), then:
python prepare.py inputs --data data
```

**2. Train.** 60,000 steps take about 8.5 hours on an RTX A5000. `--target` picks another target site.

```bash
python train.py --data data --out runs/argent
```

**3. Harmonize.** Without `--weights` this uses the paper's.

```bash
python generate.py --data data --out outputs/argent --weights runs/argent/step_060000
```

**4. Score.** The commands are at the top of each script. All of them take any method's outputs, one `<id>.nii.gz` per scan
on the 1 mm grid of `data/scan`.

| Question | Script |
|---|---|
| Can a network still name the site, at 2 mm and from the 1 mm texture? | [`evaluation/site_probe.py`](evaluation/site_probe.py) |
| Is the anatomy the same, and do volumes stay unbiased? | [`evaluation/anatomy.py`](evaluation/anatomy.py) |
| Do two scans of one person agree across scanners? | [`evaluation/travelling.py`](evaluation/travelling.py) |
| Does a person's age survive? | [`evaluation/age_probe.py`](evaluation/age_probe.py) |

The versions and settings of STGAN, IGUANe, HACA3 and Hache et al. are in [`baselines.md`](baselines.md). Run the tests with
`python -m pytest tests`.

## Before you use it

- **Research only.** Never use it for diagnosis or treatment.
- **Lesions.** It has not been tested on scans with lesions, and a small one can be lost.
- **Following one person over time.** Fine detail is drawn anew for every scan, so two scans of one person differ more than
  with other methods. It suits comparisons of groups across sites.
- **Other data.** It was trained and tested on T1-weighted scans at 3 T. Other contrasts and field strengths are untested.
- **Segmentation errors.** ARGENT draws what FastSurfer's maps say, mistakes included.

## Licences

| Part | Licence |
|---|---|
| This code | [Apache 2.0](LICENSE) |
| ARGENT's weights | [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/), the terms of ABIDE's data |
| Autoencoder, downloaded from NVIDIA | [NVIDIA's licence](https://huggingface.co/nvidia/NV-Generate-MR), research use only |
| Original scans in the picture | [ON-Harmony](https://openneuro.org/datasets/ds004712), CC0; [Warrington et al., 2025](https://doi.org/10.1038/s41597-025-04822-2) |

ARGENT cannot run without the autoencoder, so in practice it is for **non-commercial research**.
