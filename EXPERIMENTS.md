# Experiment log

It is already at the root of your repository; fill it in as you go.

**What counts as a step.** One change to the data handling, the network, the
training or the prediction, applied on top of the previous step, with the
reason you expected it to help. Another seed, a rerun or the same change twice
is not a step. An ensemble counts once, however many models are in it.

**What counts as an improvement.** The out-of-fold RMSE of the four
`group_strict` folds (the four `*_val.csv` files pooled, `eval_ok` rows) is
lower than the step before. The leaderboard does not count here.

The signature needs at least four steps that improved, in one chain from the
reference to your selected submission. Steps that did not help stay in the
table, marked "no", and the next step builds on the last one that did.

| # | change | why I expected it to help | config | fold 0 | fold 1 | fold 2 | fold 3 | out-of-fold | kept? |
|---|---|---|---|---|---|---|---|---|---|
| 0 | the reference, my own run | baseline | `configs/reference.yaml` | 0.1765 | 0.1787 | 0.2321 | 0.1744 | 0.1943 | yes |
| 1 | pretrained ImageNet ResNet-18, 512 px, fine-tuned (lr 3e-4, wd 0.01) | features learned on 1.3M photos generalise better than a small CNN trained on 1841 images | `configs/resnet18.yaml` | 0.1313 | 0.1298 | 0.1807 | 0.1440 | 0.1509 | yes |
| 2 | head lr 1e-3, backbone lr x0.3 (backbone stays at 3e-4) | the randomly initialised head needs bigger steps than the pretrained backbone, which large steps would damage | `configs/resnet18_lr.yaml` | 0.1345 | 0.1293 | 0.1574 | 0.1365 | 0.1413 | yes |
| 3 | | | | | | | | | |
| 4 | | | | | | | | | |

**Selected submission:** step __, `submissions/<file>.csv`, public RMSE ____,
checkpoint `<path or link>`.
