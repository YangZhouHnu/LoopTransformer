# Loop Transformer参数效率是否优于传统Transformer？

## Overview

- 2026年，许多大模型厂商使用loop transformer架构，例如智谱的GLM-5.4、字节的Ouro-1.4B、NVIDIA的Dory1.0-4B。
- 传统的transformer不同层用不同的参数，而loop transformer中的部分层或者所有层共用一套参数，也就是一套参数进行循环计算，这大大节省了参数的显存占用。
- 本仓库对文章“Looped Transformers are Better at Learning Learning Algorithms”进行复现，在简单的线性和非线性数据上验证loop transformer的参数效率是否高于传统的transformer，并在原架构基础上提出middle loop transformer。
- 具体而言，线性函数为线性回归算法，非线性函数为两层全连接函数。模型随机生成函数，进而随机采样生成模拟数据。
<p align="center" width="100%">
    <img width="100%" src="figure.png">
</p>

## Experiment

### Loop Transformer的参数效率更高

- 先看左图，训练阶段循环次数为b=30次，推理阶段在30次之前就基本收敛，并且随着循环次数的增加，模型预测效果保持稳定，说明loop transformer的解是稳定的，这是一个很好的性质。
- 再看右图，随着提示样本的不断增加，loop transformer的预测效果与transformer基本相同，但是loop transformer的参数量仅为trasnformer的1/12，这是因为loop transformer只有1层网络，而transformer有12层网络。这足以说明loop transformer的参数效率更高。

<p align="center" width="100%">
    <img width="100%" src="figure2.png">
</p>

- 我们还在`relu_2nn`任务上进行稳健性检验，随着循环次数的增加模型预测效果依然是稳定的，随着样本点数量的增加loop transformer可以达到与transformer几乎一致的效果，并且效果远好于三近邻算法。

<p align="center" width="100%">
    <img width="100%" src="figure2_relu_2nn.png">
</p>

- 当然，参数效率高并不代表着计算效率也更高，具体还要比较两种模型在训练阶段执行的FLOPs。我们可以对计算量进行一个大致的估算，普通transformer一次前向传播经过12个transformer block，而loop transformer一个transformer block循环计算30次。那么loop transformer的计算量约为普通transformer的2.5倍。

### Middle Loop Transformer
- 经过前面的分析我们可以得出一个结论：**Loop Transformer参数量的减少是以计算量的提升为代价的**。参数量和计算量之间存在着此消彼长的关系，我们可以通过增加参数量来降低计算量。
- 参考已有的研究，本项目提出一种全新的部分循环架构Middle Loop Transformer：共三层transformer block，相比于只有一个block模型的参数更加丰富，学习到的信息也更多。训练时第一层和最后一层只执行一次计算，中间层循环10次。那么一次前向传播执行12次计算，这和普通transformer的计算量是一致的。
- 可以看到，在线性回归任务中，middle loop transformer与loop transformer、transformer、最小二乘法的效果是几乎一致的。也就是说，**Middle Loop Transformer用25%的参数量实现了和transformer相同的预测效果，而计算量是相同的**。
- 这更加可以说明loop transformer的优越性，并且中间层循环是一个十分具有前景的方向。

<p align="center" width="100%">
    <img width="100%" src="linear_regression_in_context_comparison.png">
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