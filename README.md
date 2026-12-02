# LUCAS

Chest radiograph encoders trained with paired chest CT. Each radiograph is matched to a CT of the same patient taken within one day,
and the image encoder learns to agree with that CT volume, its report, or both.

| Model | Trained against | Weights |
|---|---|---|
| LUCAS-Tri | CT volume and CT report | [lukeingawesome/LUCAS-Tri](https://huggingface.co/lukeingawesome/LUCAS-Tri) |
| LUCAS-CT | CT volume | [lukeingawesome/LUCAS-CT](https://huggingface.co/lukeingawesome/LUCAS-CT) |
| LUCAS-Report | CT report | [lukeingawesome/LUCAS-Report](https://huggingface.co/lukeingawesome/LUCAS-Report) |

All three are DINOv2 ViT-B/14 image encoders that take 560 x 560 inputs. The feature used in the paper is the CLS token joined with the
mean of the patch tokens (1,536 values), L2-normalised, with a linear head on top.

## Install

Tested on Ubuntu 22.04 with Python 3.11, PyTorch 2.8.0 and CUDA 12.8. A CUDA GPU is needed for training; the encoders and the demo also run on a CPU.
A clean install takes about 10 minutes on a desktop computer, most of it downloading PyTorch (9 minutes measured on a fresh environment).

```bash
git clone https://github.com/lukeingawesome/LUCAS.git && cd LUCAS
pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
pip install -e .
```

## Use a pretrained encoder

```python
from lucas import load_encoder, extract_features

encoder = load_encoder("LUCAS-Tri", device="cuda")
features = extract_features(encoder, ["cxr_001.png", "cxr_002.png"], device="cuda")   # (2, 1536)
```

Images are padded to a square with black borders before resizing, as in training. `tutorial/tutorial.ipynb` goes from a labelled CSV
to a linear probe with patient-level bootstrap confidence intervals.

## Demo

`demo/images/` holds 20 posteroanterior radiographs from the NIH ChestX-ray14 dataset (20 patients; 8 with no finding, 6 with
cardiomegaly, 6 with pleural effusion), chosen by `demo/select_demo_images.py`. `demo/run_demo.py` encodes them with each LUCAS
encoder and, with `--check`, compares the 1,536-value features with `demo/expected_features.npz`; every image must reach a cosine
similarity of at least 0.9999. No fitted task heads are released, and no data from the study cohorts are included.

```bash
python demo/run_demo.py --check       # writes demo/output_features.npz and compares it with demo/expected_features.npz
pytest tests/test_demo.py             # the same check for LUCAS-Tri (pip install pytest)
```

On a CPU with 8 threads the demo takes about 2 minutes for the three encoders and the test about 40 s, using under 2 GB of memory;
`--device cuda` gives the same features (the demo runs in float32 on either device). The weights download from Hugging Face on
first use (about 350 MB per encoder). `python demo/download_nih.py` downloads the first ChestX-ray14 archive from the NIH (about
2 GB, no account needed) and confirms that the bundled images are unmodified.

## Repository

| Directory | Contents |
|---|---|
| `lucas/` | encoder loading and preprocessing, the report encoder, metrics and the logistic head |
| `data_prepare/` | DICOM to PNG conversion and a check of the training inputs |
| `training/` | training code for LUCAS-Tri, LUCAS-CT and LUCAS-Report, with the paper settings in `training/scripts/` |
| `adaptation/` | feature extraction and few-label linear probes |
| `tutorial/` | notebook walkthrough |
| `demo/` | demo radiographs and expected features |
| `tests/` | demo check |

## Data preparation

**Radiographs.** `data_prepare/dicom_to_png.py` applies the VOI LUT, inverts MONOCHROME1 images, scales to 8 bit, pads to a square and
resizes to 600 px. The training images were made this way. Use the same conversion for new data, because a different rendering
(percentile windowing, CLAHE) changes the inputs the encoders see.

```bash
python data_prepare/dicom_to_png.py --src dicoms/ --dst pngs/ --workers 8
```

**Training inputs.** Training needs three inputs.

1. `pairs.parquet`: one row per radiograph-CT pair.

   | Column | Meaning |
   |---|---|
   | `object_id` | CT study identifier |
   | `rid` | patient identifier |
   | `split` | `train`, `val` or `test`, assigned by patient |
   | `cxr_image_path` | path to the PNG |
   | `train_text` | the CT report (findings and impression) |

2. `ct_types.parquet`: the CT protocol of each study.

   | Column | Meaning |
   |---|---|
   | `object_id` | CT study identifier |
   | `ct_type_resolved` | `non-contrast`, `contrast` or `ldct`; studies with any other value are left out |

3. A CT feature folder, one pair of files per split, produced by a frozen CT encoder. The paper used a CT encoder trained with
   [JECT](https://arxiv.org/abs/2611.31849) on institutional CT scans and CT-RATE; any CT encoder that
   writes the files below can be used.
   - `{split}_ids.csv`: `object_id`, `rid`, `split`, and optionally `embedding_row`.
   - `{split}_s4_patch.npy`: float array of shape (studies, tokens, width). The paper used 343 tokens of width 1,024.
   - `test_ids.csv` is read only to confirm that no patient appears in two splits. The test features are never read.

Check the inputs before training:

```bash
python data_prepare/check_inputs.py --pairs pairs.parquet --embeddings ct_features/ --ct-types ct_types.parquet --check-images
```

## Training

Each script reproduces the paper settings on 5 GPUs with 48 GB each (global batch 240, 20 epochs, bfloat16). Set the input paths as
environment variables.

```bash
export PAIRS=pairs.parquet EMB=ct_features/ CT_TYPES=ct_types.parquet VISION=dinov2_cxr/ TEXT=chest2vec/
OUT=runs/lucas_tri    bash training/scripts/lucas_tri.sh
OUT=runs/lucas_ct     bash training/scripts/lucas_ct.sh
OUT=runs/lucas_report bash training/scripts/lucas_report.sh
```

- `VISION` is the starting image encoder, a DINOv2 ViT-B/14 folder in Hugging Face format. All three models start from the same one.
- `TEXT` is the report encoder, [chest2vec_0.6B_kor](https://huggingface.co/lukeingawesome/chest2vec_0.6B_kor) (`hf download lukeingawesome/chest2vec_0.6B_kor --local-dir chest2vec`). It is trained with LoRA (rank 16) at learning rate 1e-4.
- `SEED` sets the seed. The paper used 42, 43 and 44.
- `GPUS` selects the GPUs. The global batch stays 240 for any GPU count that divides it.
- `SUB_BATCH` (LUCAS-Tri and LUCAS-CT only) sets how many examples pass through the network at once. Lower it on GPUs with less
  memory; the loss is unchanged.

LUCAS-Tri and LUCAS-CT keep the checkpoint with the best validation retrieval between radiographs and CT studies (LUCAS-Tri averages it
with radiograph-report retrieval). LUCAS-Report keeps the checkpoint with the best radiograph-report recall at 1. A stopped run resumes
from `last.pt` when the script is run again. The selected image encoder is written to `<OUT>/encoder/` and loads with
`lucas.load_encoder("<OUT>/encoder")`.

## Adaptation

Features are extracted once, and logistic heads are then fitted from scratch on label budgets of 25 to 5,000 labels and on all labels.

```bash
python adaptation/extract_features.py --data data.csv --models LUCAS-Tri LUCAS-Report --out features/
python adaptation/adapt.py --data data.csv --features features/ --models LUCAS-Tri LUCAS-Report --out results/
```

`data.csv` needs `image_path`, `patient_id` and `label`. With a `split` column (`train` and `test`), the training rows form the label pool
and the test rows are held out. Without it, patients are split 50/50, stratified by label. Every budget uses the same label draws for
all models, and each draw keeps the prevalence of the pool. `results/adaptation.csv` reports AUROC and AUPRC per budget and model with
95% confidence intervals from a patient bootstrap of the test rows, and the paired difference to the first model listed.

## Citation

Reference to be added on publication.

## Licence

The code is released under the MIT licence (`LICENSE`). The pretrained LUCAS-Tri, LUCAS-CT and LUCAS-Report weights are released for
non-commercial research use only, under CC BY-NC 4.0. They are not a medical device, must not be used for diagnosis or treatment
decisions, and do not replace CT.

The demo radiographs are from the ChestX-ray14 dataset, provided by the NIH Clinical Center (https://nihcc.app.box.com/v/ChestXray-NIHCC).
Wang X, Peng Y, Lu L, Lu Z, Bagheri M, Summers RM. ChestX-ray8: hospital-scale chest X-ray database and benchmarks on
weakly-supervised classification and localization of common thorax diseases. IEEE CVPR 2017, 3462-3471.
