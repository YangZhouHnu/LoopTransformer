
n_gpu=0

# Linear Regression
# python scripts/train.py --config configs/base.yaml \
#    --swanlab.name "LR_baseline" \
#    --gpu.n_gpu $n_gpu

## Sparse LR
#python scripts/train.py --config configs/sparse_LR/base.yaml \
#    --swanlab.name "SparseLR_baseline" \
#    --gpu.n_gpu $n_gpu
#
## Decision Tree
# python scripts/train.py --config configs/decision_tree/base.yaml \
#    --swanlab.name "DT_baseline" \
#    --gpu.n_gpu $n_gpu

## ReLU 2NN
# python scripts/train.py --config configs/relu_2nn_regression/base.yaml \
#    --swanlab.name "ReLU2NN_baseline" \
#    --gpu.n_gpu $n_gpu

python -m torch.distributed.run --standalone --nproc_per_node="${NPROC_PER_NODE:-2}" scripts/train.py \
   --config configs/relu_2nn_regression/base.yaml \
   --training.batch_size 64 \
   --swanlab.name "ReLU2NN_baseline_DDP" \
   --gpu.n_gpu $n_gpu
