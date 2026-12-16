#!/bin/bash

# Single-task run: DMC walker_walk (vision) with IWM dynamics
cd "$(dirname "$0")/.."

GPU_ID=0
SEED=0

CUDA_VISIBLE_DEVICES=$GPU_ID \
MUJOCO_GL=egl \
MUJOCO_EGL_DEVICE_ID=$GPU_ID \
OMP_NUM_THREADS=1 \
TF_CPP_MIN_LOG_LEVEL=3 \
python train.py \
    env=dmc_vision \
    env.task=dmc_walker_walk \
    model=size12M \
    model.compile=False \
    device=cuda:0 \
    buffer.storage_device=cpu \
    seed=$SEED \
    logdir=logdir/iwm_walker_walk_seed${SEED}
