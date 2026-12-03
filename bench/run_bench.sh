#!/bin/bash
# Runs the bench_train.py matrix on ONE free GPU, one config per process.
# GPU=0 with PCI bus order is the plain 3090 on this machine (nvidia-smi index 0).
cd "$(dirname "$0")" || exit 1
PY=${PY:-python}
OUT=${OUT:-results-$(date +%m%d-%H%M).jsonl}
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=${GPU:-0}
export EXPECT_GPU=${EXPECT_GPU:-NVIDIA GeForce RTX 3090}
export TORCHINDUCTOR_COMPILE_THREADS=4  # the CPU is shared
NAME=$($PY -c "import torch; print(torch.cuda.get_device_properties(0).name)") || exit 1
[ "$NAME" = "$EXPECT_GPU" ] || { echo "selected GPU is '$NAME', expected '$EXPECT_GPU'"; exit 1; }
# 15 s per config, so the numbers are sustained clocks rather than the boost right after compiling.
run() { $PY bench_train.py --seconds 15 --out "$OUT" "$@" || echo "{\"failed\": \"$*\"}" >> "$OUT"; }

run --matmul
# Training, compiled, fp32 weights + AdamW, bf16 autocast. Two batch sizes per model.
for layout in board dm; do
  for spec in "10M 1024" "10M 2048" "50M 256" "50M 512" "200M 128" "200M 256" "400M 64" "400M 128"; do
    set -- $spec
    run --layout $layout --size $1 --batch $2 --compile
  done
done
# Eager (no torch.compile), to show what compilation is worth.
run --layout board --size 10M --batch 2048
run --layout board --size 200M --batch 256
# 1B: what fits in 24 GB, and at what speed.
run --layout board --size 1B --batch 16 --compile
run --layout board --size 1B --batch 32 --compile
run --layout board --size 1B --batch 128 --ckpt --compile
run --layout board --size 1B --batch 256 --ckpt --compile
run --layout board --size 1B --batch 64 --opt adamw8bit --compile
run --layout board --size 1B --batch 512 --opt adamw8bit --ckpt --compile
run --layout dm --size 1B --batch 128 --ckpt --compile
# Inference: one move decision, and bulk throughput (for search).
for spec in "10M 8192" "50M 4096" "200M 2048" "400M 1024" "1B 512"; do
  set -- $spec
  run --infer --layout board --size $1 --batch $2 --compile
done
for spec in "10M 8192" "200M 2048" "1B 512"; do
  set -- $spec
  run --infer --layout dm --size $1 --batch $2 --compile
done
echo "done: $OUT"
