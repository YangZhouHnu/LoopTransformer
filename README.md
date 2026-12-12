# Loop Transformer参数效率是否优于传统Transformer？

## Overview

- 2026年，许多大模型厂商使用loop transformer架构，例如智谱的GLM-5.4、字节的Ouro-1.4B、NVIDIA的Dory1.0-4B。
- 传统的transformer不同层用不同的参数，而loop transformer中的部分层或者所有层共用一套参数，也就是一套参数进行循环计算，这大大节省了参数的显存占用。
- 本仓库对文章“Looped Transformers are Better at Learning Learning Algorithms”进行复现，在线性回归、决策树这类算法上验证loop transformer的参数效率是否高于传统的transformer，并尝试对原论文进行拓展和优化。
<p align="center" width="100%">
    <img width="100%" src="figure.png">
</p>

## Experiment

### loop transformer的参数效率更高

- 先看左图，训练阶段循环次数为b=30次，推理阶段在30次之前就基本收敛，并且随着循环次数的增加，模型预测效果保持稳定，说明loop transformer的解是稳定的，这是一个很好的性质。
- 再看右图，随着提示样本的不断增加，loop transformer的预测效果与transformer基本相同，但是loop transformer的参数量仅为trasnformer的1/12，这是因为loop transformer只有1层网络，而transformer有12层网络。这足以说明loop transformer的参数效率更高。
- 当然，参数效率高并不代表着计算效率也更高，具体还要比较两种模型在训练阶段执行的FLOPs。但从本实验的结果来看，在控制无关因素相同的情况下，两种模型训练时间都约为4h，说明至少在线性回归这类问题上loop transformer计算效率并不低。

<p align="center" width="100%">
    <img width="100%" src="figure2.png">
</p>

## Setup
Please install and activate the environment through
```shell
conda env create -f environment.yml
conda activate loop_tf
```

## Running Experiments
- For standard transformer training, refer to and execute  `bash exec/script_baseline.sh`.
- For looped transformer training, refer to and execute `bash exec/script_loop.sh`.
  - The parameter `b` determines the maximum loop iteration during training.
  - The parameter `T` sets the loop window size.
- To probe a trained model, refer to and execute `bash exec/script_probe.sh`.
- To work with the OpenML dataset for both standard and looped transformers, refer to and execute `bash exec/script_openml.sh`.
- To plot and compare with baseline methods, refer to notebooks in the `jupyter_notebooks` folder.

## How to run on Kaggle
- Zip the project.
```
cd /mnt/d/实习项目

zip -r looped_transformer.zip looped_transformer \
    -x "looped_transformer/results2/*" \
       "looped_transformer/results2"
```
- Delete the original file.
```
!rm -rf /kaggle/working/looped_transformer
```
- Install the environment.
```
# 1. Install Miniconda
!wget -q https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-x86_64.sh \
    -O /kaggle/working/miniconda.sh

!bash /kaggle/working/miniconda.sh -b -p /kaggle/working/miniconda3

# 2. Accept Anaconda Terms of Service
!/kaggle/working/miniconda3/bin/conda tos accept \
    --override-channels --channel https://repo.anaconda.com/pkgs/main

!/kaggle/working/miniconda3/bin/conda tos accept \
    --override-channels --channel https://repo.anaconda.com/pkgs/r

# 3. Create Conda environment
!/kaggle/working/miniconda3/bin/conda env create \
    -n looped_transformer \
    -f /kaggle/input/datasets/parkerryan01/lptf-code3/looped_transformer/environment.yml

# 4. Copy project code
!mkdir -p /kaggle/working/looped_transformer

!cp -r /kaggle/input/datasets/parkerryan01/lptf-code3/looped_transformer/. \
    /kaggle/working/looped_transformer/

%cd /kaggle/working/looped_transformer

# 5. Fix shell script line endings
!sed -i 's/\r$//' exec/script_baseline.sh
!sed -i 's/\r$//' exec/script_loop.sh

# 6. Start Baseline training
!PYTHONUNBUFFERED=1 /kaggle/working/miniconda3/bin/conda run --no-capture-output \
    -n looped_transformer bash exec/script_baseline.sh
```

- Zip the output.
```
!cd /kaggle/working/looped_transformer/results2 && \
zip -r /kaggle/working/relu_2nn_baseline.zip relu_2nn_baseline
```
- Watch the loss by swanlab.
```
swanlab watch -l "results2/relu_2nn_baseline/1212073758-ReLU2NN_baseline_DDP-319b/swanlog"
```
## Git
- commit the codes.
```
git status
git add .
git commit -m "Update training code"
git push
```