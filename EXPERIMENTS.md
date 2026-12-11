# Experiment log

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
| 3 | 768 px input (was 512) | the label depends on fine blur and small type, which 512 px downsampling washes out | `configs/resnet18_lr_768.yaml` | 0.1346 | 0.1288 | 0.1707 | 0.1311 | 0.1441 | no |
| 4 | ensemble: mean of the 512 px (step 2) and 768 px (step 3) fold models | the two resolutions make different errors (prediction correlation 0.91), so averaging cancels part of them | `configs/ensemble.yaml` | 0.1267 | 0.1232 | 0.1565 | 0.1292 | 0.1362 | yes |
| 5 | horizontal-flip TTA on step 4's ensemble | training already mirrors, so both views are in-distribution; averaging them reduces prediction noise (alone: 512 px 0.1413 -> 0.1399, 768 px 0.1441 -> 0.1437) | `configs/ensemble_tta.yaml` | 0.1275 | 0.1223 | 0.1554 | 0.1286 | 0.1357 | yes |
| 6 | backbone ResNet-18 -> ConvNeXt-tiny (same recipe as step 2, 512 px; batch 8 to fit 4 GB) | a modernised ConvNet with a much stronger ImageNet backbone (82.5 % vs ~70 % top-1) extracts finer texture features | `configs/convnext_tiny.yaml` | 0.1277 | 0.1243 | 0.1477 | 0.1268 | 0.1330 | yes |
| 7 | ensemble: ConvNeXt-tiny added to step 5's ResNet ensemble, equal weight per checkpoint, flip TTA | ConvNeXt and the ResNets make different errors (correlation 0.92), so averaging cancels part of them | `configs/ensemble_convnext_tta.yaml` | 0.1239 | 0.1182 | 0.1477 | 0.1228 | 0.1301 | yes |
| 8 | ConvNeXt-tiny at 768 px (was 512); batch 4 with 2-step gradient accumulation, so 8 photographs per step as before | the label depends on fine blur and small type: at 512 px a 9 pt letter is ~5 px, at 768 px ~8 px; ConvNeXt's 7x7 depthwise kernels can use them | `configs/convnext_tiny_768.yaml` | 0.1228 | 0.1216 | 0.1254 | 0.1126 | 0.1202 | yes |
| 9 | ensemble: ConvNeXt-tiny 512 px (step 6) added to step 8's model, equal weight, flip TTA as in step 7 | the two resolutions make different errors (correlation 0.91), and flip TTA has helped every model so far | `configs/ensemble_convnext_768_512_tta.yaml` | 0.1178 | 0.1148 | 0.1287 | 0.1142 | 0.1195 | yes |
| 10 | drop the 512 px models from step 9's ensemble: the four 768 px models alone, flip TTA | the 512 px model is much weaker on the hardest fold (fold 2: 0.1477 vs 0.1254), and with equal weight it pulled step 9's fold 2 up (0.1254 -> 0.1287) | `configs/convnext_768_tta.yaml` | 0.1217 | 0.1193 | 0.1247 | 0.1117 | 0.1191 | yes |

**Selected submissions:**
1. step 10, `submissions/convnext_768_tta.csv`, public RMSE 0.14174, checkpoints: the four `convnext_tiny_768_fold?_seed42.pt` (links, sizes and SHA-256 in README.md).
2. step 7, `submissions/ensemble_convnext_tta.csv`, public RMSE 0.15684, checkpoints: twelve files (links, sizes and SHA-256 in README.md).
