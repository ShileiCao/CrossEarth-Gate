#!/bin/bash

export CUDA_VISIBLE_DEVICES=1
BENCHMARKS=DA #DG / DA
TASK=u2r #subms temms troms trorf pr2r pi2r / pr2vi vi2pr r2u u2r
METHOD=crossearth_gate
MODEL=""

python tools/test.py\
    --config configs/${BENCHMARKS}/dinov2/${METHOD}/${TASK}.py \
    --checkpoint ${MODEL}\
    --work-dir "work_dirs/${TASK}/${BENCHMARKS}/${METHOD}" 