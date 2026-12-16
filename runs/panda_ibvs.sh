#!/bin/bash

cd "$(dirname "$0")/.."

GPU_ID=0
SEED=0

CUDA_VISIBLE_DEVICES=$GPU_ID \
OMP_NUM_THREADS=1 \
TF_CPP_MIN_LOG_LEVEL=3 \
python3 train.py \
    env=panda_vision \
    env.task=panda_dense_v3 \
    model=size12M \
    model.compile=False \
    device=cuda:0 \
    buffer.storage_device=cpu \
    seed=$SEED \
    logdir=logdir/panda_v3_seed${SEED}
