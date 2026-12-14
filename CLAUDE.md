# CLAUDE.md

## What this is

Code for "Fast Few-Shot Classification by Few-Iteration Meta-Learning" (FIML, Tripathi et al., ICRA 2021).
A MetaOptNet-derived few-shot classification framework: an embedding network (ResNet-12 or
WideResNet-28-10) plus a base learner (`models/dimp_heads.py`) that fits a linear classifier per
episode with a few unrolled steepest-descent (Gauss-Newton) iterations on a learned robust hinge/L2
loss plus a transductive Shannon-entropy term on the query set. Dense (per-spatial-location)
features are classified and fused with learned weights (`models/fusion.py`).

## Layout

- `train.py`: episodic meta-training (`--head FIML|ProtoNet|Ridge|R2D2|SVM`, `--network ResNet_DC|WideResNet_DC|...`,
  `--dataset miniImageNet|tieredImageNet|CIFAR_FS|FC100`). FIML heads need `--algorithm-type DiMP` (default);
  MetaOptNet heads need `--algorithm-type Other` and `--DC-support False --DC-query-inner False`.
- `train_finetune.py`: shot-specific fine-tuning of a trained model.
- `test.py`: meta-test on 1000 episodes (prints accuracy with 95% CI every 50 episodes).
- `data/*.py`: Gidaris & Komodakis episodic loaders over MetaOptNet's pickles; dataset dirs are
  hard-coded module constants.
- `models/`: backbones, `classification_heads.py` (MetaOptNet heads), `dimp_heads.py` (FIML base learner),
  `fusion.py` (dense score fusion), `libs/tensorlist.py` (pytracking TensorList).

## Known issues (fixed in the Docker image by `docker/patch_fiml.py`, upstream files untouched)

- `train.py` reads `opt.few_shot_loss_weight` / `opt.classifier_loss_weight` that the parser never defines.
- `TensorList.__getattr__` forwards `__torch_function__` (breaks `torch.autograd.grad` on torch >= 1.7).
- `dimp_heads._compute_loss` mixes a CPU entropy weight with CUDA tensors.
- `random.sample(dict_keys)` fails on Python >= 3.11.
- Dataset dirs, 1000 batches/epoch and the 20/40/50-epoch LR drops are hard-coded; the patch makes them
  configurable (`FIML_<DATASET>_DIR`, `FIML_BATCHES_PER_EPOCH`, LR drops scaled to `--num-epoch`).
- The learned fusion weights (`fusion_mod`) are not saved in the checkpoint; test.py re-initialises them
  (uniform after softmax, i.e. plain averaging of dense scores).
- With the code default `--entropy-weight 1e3` (initial transductive weight) FIML meta-training collapses
  on CIFAR-FS (train/val accuracy stays at the 20 % chance level: every query is pushed to one class);
  an initial value of 10 or 1 (still learned) trains normally. `docker/run_demo.sh` uses 10.
- test.py's defaults differ from train.py (`--norm-feat 0`, `--steepest-descent-iter 10`): pass the training values.

## Docker

```
docker build -t osrr/4rdhendu__fiml:demo .
pip install gdown && docker/fetch_cifar_fs.sh <data>/CIFAR_FS        # 167 MB, MetaOptNet's public Drive file
docker run --rm --gpus all --shm-size 8g -v <data>/CIFAR_FS:/data/CIFAR_FS:ro osrr/4rdhendu__fiml:demo
```

The default command (`docker/run_demo.sh`) meta-trains FIML on CIFAR-FS for a short smoke schedule and
meta-tests 5-way 1-shot and 5-shot, printing `[demo] RESULT: PASS|FAIL`. Environment variables
`EPOCHS`, `BATCHES`, `VAL_EPISODES`, `TEST_EPISODES`, `ENTROPY_WEIGHT`, `OUT_DIR` and
`VARIANTS` (`fiml`, `fiml_notrans`, `protonet`) size the run; see the Dockerfile header. A GPU is required (the code calls `.cuda()` everywhere).
