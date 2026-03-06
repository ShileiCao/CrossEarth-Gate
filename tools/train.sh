#!/bin/bash
export CUDA_VISIBLE_DEVICES=3

BENCHMARKS=DA #DG / DA
TASK=u2r  #subms temms troms trorf pi2r pr2r / pr2vi vi2pr r2u u2r
METHOD=crossearth_gate

python tools/train.py\
    --config configs/${BENCHMARKS}/dinov2/${METHOD}/${TASK}.py \
    --work-dir "work_dirs/${TASK}/${BENCHMARKS}/${METHOD}" > log/${TASK}.log 2>&1 &

