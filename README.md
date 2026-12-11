# Snap or Retake: Document Photo Usability

One photograph of a printed page in, one number out: how well OCR will read it
(usability = 1 − CER). Built on the course's reference solution.

**Final model (experiment log, step 10):** ConvNeXt-tiny, ImageNet-pretrained,
fine-tuned on grey 768 × 768 px pages; the four fold models are averaged, and
every photograph is also predicted mirrored left-right (flip TTA).

| RMSE | 4-fold CV (`group_strict`) | public leaderboard |
|---|---|---|
| the reference | 0.1943 | 0.216 |
| **this solution (step 10)** | **0.1191** | **0.14174** |

How it got there, one validated step at a time: [EXPERIMENTS.md](EXPERIMENTS.md).

## What changed compared with the reference

* `src/model.py`: `PretrainedCNN`, a torchvision ImageNet backbone (ResNet-18 or
  ConvNeXt-tiny) with a [mean | max] pooling head; separate learning rates for
  the new head and the pretrained backbone (`backbone_lr`).
* `src/train.py`: gradient accumulation (`accum_steps` in the config; 1, the
  default, is the original loop), so ConvNeXt-tiny at 768 px trains with 8
  photographs per step on a 4 GB GPU.
* `src/evaluate.py`, `src/predict.py`: `--tta`, which averages the prediction
  of the photograph and of its mirror image.
* `scripts/predict_val.py`: re-predicts each fold model's validation fold
  (with `--tta` if asked). `scripts/oof.py`: the pooled out-of-fold RMSE of
  one model, or of an ensemble of several (their predictions averaged).
* `configs/`: one config per step of the experiment log. The header of each
  config holds the exact commands that produced its numbers.

Augmentation stays as in the reference (mirror and shift only): blur,
brightness and contrast are what the label measures.

## Set it up

Docker, as in the labs:

```bash
cp .env.example .env          # Windows PowerShell: Copy-Item .env.example .env
docker compose build
docker compose run --rm dev python scripts/check_env.py
```

With an NVIDIA GPU, uncomment the `COMPOSE_FILE` line for your operating system
in `.env`; `check_env.py` then prints the card's name. Training logs to Weights
& Biases: put your key after `WANDB_API_KEY=` in `.env`, or set
`WANDB_MODE=disabled` there to turn logging off.

## The data

Nothing in `data/` is in git. Put these four in `data/raw/`:

```
data/raw/train.csv                the labels and the grouping columns (training dataset)
data/raw/train/                   1841 training photographs (training dataset)
data/raw/test/                    1628 test photographs (the competition's Data tab)
data/raw/sample_submission.csv    the image_id of every test photograph (the competition's Data tab)
```

Then resize every photograph once (about 3 minutes):

```bash
docker compose run --rm dev python -m src.prepare
```

## Reproduce the selected submission (step 10)

**1. The four fold models.** Either download them (section
[Checkpoints](#checkpoints)):

```bash
mkdir -p models/convnext_tiny_768
for k in 0 1 2 3; do curl -L -o models/convnext_tiny_768/convnext_tiny_768_fold${k}_seed42.pt https://github.com/donatsapi/snap-or-retake/releases/download/v1.0/convnext_tiny_768_fold${k}_seed42.pt; done
```

or train them (about 6.5 hours on a 4 GB GTX 1650; the ImageNet weights are
downloaded on the first run):

```bash
docker compose run --rm dev bash -c 'for k in 0 1 2 3; do python -m src.train --fold $k --config configs/convnext_tiny_768.yaml --out models/convnext_tiny_768; done'
```

**2. The submission** (no network access needed):

```bash
docker compose run --rm dev bash -c 'python -m src.predict models/convnext_tiny_768/*_fold?_*.pt --tta --batch-size 4 --out submissions/convnext_768_tta.csv'
docker compose run --rm dev python scripts/check_submission.py submissions/convnext_768_tta.csv
```

**3. Its out-of-fold RMSE** (0.1191; needs the fold models trained here, since
their `*_val.csv` files are written by training):

```bash
docker compose run --rm dev python scripts/predict_val.py models/convnext_tiny_768 --out models/convnext_tiny_768_tta --tta --batch-size 4
docker compose run --rm dev python scripts/oof.py models/convnext_tiny_768_tta
```

## Every other step

Each row of [EXPERIMENTS.md](EXPERIMENTS.md) names a config. A single-model
config trains with

```bash
docker compose run --rm dev bash -c 'for k in 0 1 2 3; do python -m src.train --fold $k --config configs/<name>.yaml --out models/<folder>; done'
docker compose run --rm dev python scripts/oof.py models/<folder>
```

and an ensemble or TTA config (`ensemble*.yaml`, `convnext_768_tta.yaml`) lists
its members and, in its header, the `predict_val.py`, `oof.py` and `src.predict`
commands. The second selected submission is step 7
(`configs/ensemble_convnext_tta.yaml`).

## Checkpoints

Too large for git (GitHub's limit is 100 MB per file), so they are attached to
the release [v1.0](https://github.com/donatsapi/snap-or-retake/releases/tag/v1.0).
Download link of a file: `https://github.com/donatsapi/snap-or-retake/releases/download/v1.0/<file name>`.

**Selected submission 1, step 10** (`models/convnext_tiny_768/`), each 111,350,652 bytes:

| file | SHA-256 |
|---|---|
| convnext_tiny_768_fold0_seed42.pt | 9549d66d19efa9deb84965e2084d0722282e8c87826306b76c8b6df9d1b6c4e1 |
| convnext_tiny_768_fold1_seed42.pt | 495a02a6d81bddb9f07bdbd08f1d489f410ab25e057c6eba4e61569e050fc596 |
| convnext_tiny_768_fold2_seed42.pt | db52eb7555be57d0a6541a1a509e725136f1b191052d36691696df7f74278bb4 |
| convnext_tiny_768_fold3_seed42.pt | 80ecc446c0ed63850c4fe9d9c2f19adbf251e0911ceb423302ca485dce6a9574 |

**Selected submission 2, step 7:**

| folder | file | bytes | SHA-256 |
|---|---|---|---|
| models/convnext_tiny/ | convnext_tiny_512_fold0_seed42.pt | 111,350,652 | 09e437486a967d1442faca0652dd96e0048d84c28ab666bfc29f1ce8e54a1baf |
| models/convnext_tiny/ | convnext_tiny_512_fold1_seed42.pt | 111,350,652 | 4f364ad212a3f79e36945d69368d256c8351852b916a6cc6bb661c7acb7b7087 |
| models/convnext_tiny/ | convnext_tiny_512_fold2_seed42.pt | 111,350,652 | cf74f5da6676d4c0852797fcfd49478cf6c57015cc685c8b18312c1b5c512f58 |
| models/convnext_tiny/ | convnext_tiny_512_fold3_seed42.pt | 111,350,652 | 11df16d87d60cee845fc6ef6a99704183eeda2636563f59818c85e4e663a1f5c |
| models/resnet18_lr/ | resnet18_512_fold0_seed42.pt | 44,792,826 | 4a0c321c75f3e1a4e9d89454b63d1ed8b8f77a4ed66d10e040e907911a78dc01 |
| models/resnet18_lr/ | resnet18_512_fold1_seed42.pt | 44,792,826 | c0f48603f890fc0c700a238a17dec62ddad99b811a3b746e35b5975a5291d68a |
| models/resnet18_lr/ | resnet18_512_fold2_seed42.pt | 44,792,826 | 4816651a6991aa86fefa8f8f77e76bb1ef73969807908cfbbf79988e0537b3d4 |
| models/resnet18_lr/ | resnet18_512_fold3_seed42.pt | 44,792,826 | 653b2144e7a76b2d1810ee4a0188fddb05de66b41ced1a71507036baa1181084 |
| models/resnet18_lr_768/ | resnet18_768_fold0_seed42.pt | 44,792,826 | 7d8c37f091d5858616167f5dbde2dbed6175796b4d2a761f6dfaf7176ab5dd95 |
| models/resnet18_lr_768/ | resnet18_768_fold1_seed42.pt | 44,792,826 | ebe826fdd2b1a0732ab8c9d9e89abc0ddcde329f742a5863ac9b8ef3dd48c5f5 |
| models/resnet18_lr_768/ | resnet18_768_fold2_seed42.pt | 44,792,826 | f817b51e1ed458a11531bcf286511190fe49e7fa2457d1f05ac9fb33f6105272 |
| models/resnet18_lr_768/ | resnet18_768_fold3_seed42.pt | 44,792,826 | 4b98555c48c36103c92a46a835b48099da6bd760b2014f64bd5a5c23c9b6ca82 |

## External resources

* torchvision ConvNeXt-tiny, ImageNet-1k weights (`weights="DEFAULT"`):
  https://pytorch.org/vision/stable/models/generated/torchvision.models.convnext_tiny.html
* torchvision ResNet-18, ImageNet-1k weights (`weights="DEFAULT"`):
  https://pytorch.org/vision/stable/models/generated/torchvision.models.resnet18.html

No other data. Prediction uses only the photograph and the checkpoints.

## Hardware

Everything was trained locally on an NVIDIA GTX 1650 (4 GB). ConvNeXt-tiny
needs batch 8 at 512 px and batch 4 (with 2-step accumulation) at 768 px to fit
in 4 GB; on a larger GPU the same configs run unchanged.
