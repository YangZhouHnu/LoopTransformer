n_gpu=0

# Linear Regression (three blocks, shared middle block)
python -m torch.distributed.run --standalone --nproc_per_node="${NPROC_PER_NODE:-2}" scripts/train.py \
   --config configs/base_middle_loop.yaml \
   --swanlab.name "LR_middle_loop" \
   --gpu.n_gpu $n_gpu