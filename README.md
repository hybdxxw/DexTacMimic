# DexTacMimic: Toward Long-Horizon Dexterous Manipulation via Touch World Modeling

<p align="center">
  <a href="https://hybdxxw.github.io/DexTacMimic/">
    <img src="https://img.shields.io/badge/Project-Page-2b7de9?style=flat-square" alt="Project Page">
  </a>
  <a href="https://arxiv.org/abs/2612.43260">
    <img src="https://img.shields.io/badge/arXiv-2612.43260-b31b1b?style=flat-square" alt="arXiv">
  </a>
</p>

<p align="center">
  <img src="assets/teaser.png" alt="DexTacMimic Teaser" width="96%">
</p>

## Overview

**DexTacMimic** is a visuotactile framework for long-horizon dexterous manipulation that decouples hierarchical contact world modeling from closed-loop action execution. A three-level **Hierarchical Touch World Model** learns how actions change distributed palm-and-finger contact forces, proprioception, and visual features purely in sensor space, while estimating grasp stability, task progress, occlusion-aware visual beliefs, and cross-phase subgoals. The detached hierarchical context modulates a **Visuotactile Action Policy** via residual FiLM, integrating cleanly into both **BC-RNN** (DexMimicGen) and **ACT** (DexArena).

<p align="center">
  <img src="assets/method.png" alt="DexTacMimic Method Overview" width="96%">
</p>

## Repository Structure

```text
.
├── dexmimicgen/    # MuJoCo DexMimicGen: tactile env, data harvesting, BC-RNN + Hierarchical TWM, evaluation
├── dexarena/       # SAPIEN DexArena: Sharpa tactile sensor, dataset prep, DexTacMimic-ACT, evaluation
├── assets/         # Paper figures
└── requirements.txt
```

## DexMimicGen (MuJoCo · BC-RNN)

Install [robosuite](https://github.com/ARISE-Initiative/robosuite), [DexMimicGen](https://github.com/NVlabs/dexmimicgen), and `requirements.txt`.

**1. Harvest visuotactile demonstrations:**
```bash
python dexmimicgen/harvest_data.py \
  --hdf5 /path/to/TwoArmLiftTray.hdf5 \
  --out_dir ./datasets/TwoArmLiftTray \
  --n_train 250 --n_val 30 --test_start 800 --n_test 50 --workers 6
```

**2. Train policy** (`--arm`: `rgb_pyramid_rnn_vt` for DexTacMimic, `rgb_pyramid_rnn_v` for vision-only, `rgb_bc_rnn` for BC-RNN; set `--p_occ 0.15` for occlusion-augmented training):
```bash
python dexmimicgen/rgb_train.py \
  --train_h5 ./datasets/TwoArmLiftTray/train.h5 \
  --val_h5 ./datasets/TwoArmLiftTray/val.h5 \
  --manifest ./datasets/TwoArmLiftTray/manifest.json \
  --arm rgb_pyramid_rnn_vt \
  --out_dir ./runs/TwoArmLiftTray/dextacmimic \
  --seed 0 --epochs 600 --steps_per_epoch 500 --batch_size 16 \
  --seq_len 10 --crop_size 76 --lr 1e-4 --p_occ 0.0 --p_tac_drop 0.10 \
  --val_every 50 --skip_closedloop 1
```

**3. Evaluate** (nominal, reduced friction, visual occlusion, and tactile interventions):
```bash
python dexmimicgen/rgb_eval.py \
  --ckpt ./runs/TwoArmLiftTray/dextacmimic/best.pt \
  --manifest ./datasets/TwoArmLiftTray/manifest.json \
  --out_json ./eval/TwoArmLiftTray.json \
  --split test --n_episodes 50 --friction_scale 0.55 \
  --conditions normal low_friction occluded \
  --tactile_modes normal zero permute --workers 4
```

## DexArena (SAPIEN · Sharpa · ACT)

Install [DexArena](https://github.com/dexarena/DexArena) and set `export DEXARENA_ROOT=/path/to/DexArena`.

Supported tasks (`--env_id`): `DrawerPlugOpenDrawer-Sharpa-v1`, `MealPreparationOpenLunchBox-Sharpa-v1`, `NutBoltTurnNut-Sharpa-v1`, `PackageOpeningOpenPackage-Sharpa-v1`, `CabinetPouringUnscrewCap-Sharpa-v1`, `DrawerPlugInsertPlug-Sharpa-v1`.

**1. Prepare visuotactile ACT dataset:**
```bash
python dexarena/dexarena_prep_act_tactile.py \
  --env_id CabinetPouringUnscrewCap-Sharpa-v1 \
  --demo_root $DEXARENA_ROOT/data/sharpa \
  --out_root ./act_datasets_256 --image_size 256 --workers 4
```

**2. Train policy** (`--arm`: `dextac_act` or `dextac_act_v`):
```bash
python dexarena/dextac_act.py \
  --dataset_dir ./act_datasets_256/CabinetPouringUnscrewCap-Sharpa-v1/act_data \
  --out_dir ./runs_dextac_act/CabinetPouringUnscrewCap-Sharpa-v1/dextac_act \
  --arm dextac_act --seed 1 --steps 20000 --batch_size 16 --lr 1e-4 \
  --chunk_size 25 --seq_len 8 --p_occ 0.15 --p_tac_drop 0.10 --save_every 4000
```

**3. Evaluate:**
```bash
python dexarena/dexarena_act_eval_perturbed.py \
  --policy_type dextac_act \
  --ckpt ./runs_dextac_act/CabinetPouringUnscrewCap-Sharpa-v1/dextac_act/ckpt_16000.pt \
  --env_id CabinetPouringUnscrewCap-Sharpa-v1 \
  --demo_root $DEXARENA_ROOT/data/sharpa \
  --out_json ./eval_dextac_act/UnscrewCap.json \
  --n_episodes 50 --eval_seed 50000 --eval_reconfig_freq 1 \
  --conditions normal low_friction occluded \
  --tactile_modes normal zero permute --friction_scale 0.55
```

## Checkpoints

Pretrained checkpoints will be released soon.

## Citation

```bibtex
@misc{hu2026dextacmimic,
  title         = {DexTacMimic: Toward Long-Horizon Dexterous Manipulation
                   via Touch World Modeling},
  author        = {Yibiao Hu and Haoyu Zhao and Xudong Wang and Weiguang Zhao
                   and Xun Xu and Ziyi Ye and Hong Han and Zuxuan Wu
                   and Shuicheng Yan},
  year          = {2026},
  eprint        = {2612.43260},
  archivePrefix = {arXiv},
  primaryClass  = {cs.RO},
  url           = {https://arxiv.org/abs/2612.43260}
}
```
