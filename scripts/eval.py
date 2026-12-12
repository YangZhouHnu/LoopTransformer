import os
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import matplotlib.pyplot as plt


# =========================================================
# 1. 基础配置
# =========================================================

ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(0, str(ROOT / "scripts"))

from models import build_model
from tasks import get_task_sampler


DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

D = 20
MAX_CONTEXT = 40
N_PROMPTS = 1280
BATCH_SIZE = 64

MAX_LOOPS = 100

LOOP_RIGHT_STEPS = 30

N_BOOTSTRAP = 1000


BASELINE_CKPT = (
    ROOT / "results2/linear_regression_baseline/1209163612-LR_baseline-ffc7/model_99999.pt"
)

LOOP_CKPT = (
    ROOT / "results2/linear_regression_loop/1209221952-LR_loop_L1_ends{30}_T{15}-1d08/model_99999.pt"
)


# =========================================================
# 2. 构建并加载模型
# =========================================================

def make_config(family, n_layer):

    return SimpleNamespace(
        family=family,
        n_dims=D,
        n_positions=101,
        n_embd=256,
        n_layer=n_layer,
        n_head=8,
        pred_type="regression",
        loop_func="z=f(x+z)",
    )


def load_model(checkpoint_path, family, n_layer):

    model = build_model(
        make_config(family, n_layer)
    ).to(DEVICE)

    checkpoint = torch.load(
        str(checkpoint_path),
        map_location=DEVICE
    )

    if "model" in checkpoint:
        state_dict = checkpoint["model"]

    elif "model_state_dict" in checkpoint:
        state_dict = checkpoint["model_state_dict"]

    else:
        state_dict = checkpoint

    # 兼容 torch.compile 保存的参数前缀
    state_dict = {
        (k[len("_orig_mod."):]
         if k.startswith("_orig_mod.") else k): v
        for k, v in state_dict.items()
    }

    model.load_state_dict(state_dict)
    model.eval()

    print(
        f"Loaded {family}: "
        f"{sum(p.numel() for p in model.parameters()):,} parameters"
    )

    return model


# =========================================================
# 3. 生成统一的测试数据
# =========================================================

def generate_test_data():

    sampler = get_task_sampler(
        task_name="linear_regression",
        batch_size=N_PROMPTS,
        n_points=MAX_CONTEXT + 1,
        n_dims=D,
        n_dims_truncated=D,
        device=torch.device("cpu"),
    )

    task = sampler()

    xs = task.xs.float()
    ys = task.ys.float()

    print("Test data:", xs.shape, ys.shape)

    return xs, ys


# =========================================================
# 4. 图一：Loop extrapolation
# =========================================================

def evaluate_loop_extrapolation(model, xs, ys):

    all_errors = []

    with torch.no_grad():

        for start in range(0, N_PROMPTS, BATCH_SIZE):

            end = min(start + BATCH_SIZE, N_PROMPTS)

            xb = xs[start:end].to(DEVICE)
            yb = ys[start:end].to(DEVICE)

            # 固定40个上下文样本 + 1个测试样本
            pred_list = model(
                xb,
                yb,
                0,
                MAX_LOOPS
            )

            # 每次循环，只评估最后一个测试点
            errors = torch.stack([
                (pred[:, -1] - yb[:, -1]).square() / D
                for pred in pred_list
            ], dim=1)

            all_errors.append(errors.cpu())

    all_errors = torch.cat(all_errors, dim=0).numpy()

    # [1280, 100] -> [100]
    mean_errors = all_errors.mean(axis=0)

    return mean_errors


# =========================================================
# 5. 图二：模型预测误差
# =========================================================

def evaluate_model_at_k(
    model,
    xs,
    ys,
    k,
    is_looped=False,
    n_loops=30,
):

    errors = []

    with torch.no_grad():

        for start in range(0, N_PROMPTS, BATCH_SIZE):

            end = min(start + BATCH_SIZE, N_PROMPTS)

            # 前 k 个上下文样本 + 固定测试样本
            xb = torch.cat(
                [
                    xs[start:end, :k],
                    xs[start:end, -1:]
                ],
                dim=1
            ).to(DEVICE)

            yb = torch.cat(
                [
                    ys[start:end, :k],
                    ys[start:end, -1:]
                ],
                dim=1
            ).to(DEVICE)

            if is_looped:

                pred_list = model(
                    xb,
                    yb,
                    n_loops - 1,
                    n_loops
                )

                pred = pred_list[-1][:, -1]

            else:

                pred = model(xb, yb)[:, -1]

            target = yb[:, -1]

            error = (pred - target).square() / D

            errors.append(error.cpu())

    return torch.cat(errors).numpy()


# =========================================================
# 6. Least Squares 基准
# =========================================================

def evaluate_least_squares(xs, ys, k):

    x_test = xs[:, -1:, :].to(DEVICE)
    y_test = ys[:, -1].to(DEVICE)

    if k == 0:

        pred = torch.zeros_like(y_test)

    else:

        X = xs[:, :k, :].to(DEVICE)
        y = ys[:, :k].to(DEVICE)

        # 最小范数最小二乘解
        w_hat = torch.linalg.pinv(X) @ y.unsqueeze(-1)

        pred = torch.bmm(
            x_test,
            w_hat
        ).squeeze(-1).squeeze(-1)

    error = (pred - y_test).square() / D

    return error.cpu().numpy()


# =========================================================
# 7. Bootstrap 置信区间
# =========================================================

def bootstrap_ci(errors, seed=42):

    errors = np.asarray(errors)

    rng = np.random.RandomState(seed)

    indices = rng.randint(
        0,
        len(errors),
        size=(N_BOOTSTRAP, len(errors))
    )

    bootstrap_means = errors[indices].mean(axis=1)

    mean = errors.mean()

    lower = np.percentile(bootstrap_means, 5)
    upper = np.percentile(bootstrap_means, 95)

    return mean, lower, upper


# =========================================================
# 8. 绘制两张图
# =========================================================

def plot_results(loop_errors, right_results):

    plt.rcParams["font.family"] = "serif"

    fig, axes = plt.subplots(
        1, 2,
        figsize=(10, 3.4)
    )

    # -------------------------
    # Left: Loop extrapolation
    # -------------------------

    ax = axes[0]

    iterations = np.arange(1, MAX_LOOPS + 1)

    ax.plot(
        iterations,
        np.maximum(loop_errors, 1e-8),
        color="#b20d3a",
        linewidth=2,
        label="Looped transformer"
    )

    ax.set_yscale("log")

    ax.set_xlabel("loop iterations")
    ax.set_ylabel("squared error")

    ax.set_xlim(0, 100)
    ax.set_ylim(7e-4, 1.2)

    # -------------------------
    # Right: In-context examples
    # -------------------------

    ax = axes[1]

    colors = {
        "Least squares": "#c9c9c9",
        "Looped transformer": "#b20d3a",
        "Transformer": "#4654b5",
    }

    styles = {
        "Least squares": "-",
        "Looped transformer": "-",
        "Transformer": "--",
    }

    contexts = np.arange(MAX_CONTEXT + 1)

    for name, error_list in right_results.items():

        stats = np.array([
            bootstrap_ci(err, seed=42 + i)
            for i, err in enumerate(error_list)
        ])

        mean = stats[:, 0]
        lower = stats[:, 1]
        upper = stats[:, 2]

        ax.plot(
            contexts,
            mean,
            color=colors[name],
            linestyle=styles[name],
            linewidth=2,
            label=name
        )

        ax.fill_between(
            contexts,
            lower,
            upper,
            color=colors[name],
            alpha=0.15
        )

    ax.set_xlabel("in-context examples")
    ax.set_ylabel("squared error")

    ax.set_xlim(0, 40)
    ax.set_ylim(0, 1.05)

    # 统一图例
    handles, labels = axes[1].get_legend_handles_labels()

    fig.legend(
        handles,
        labels,
        loc="center left",
        bbox_to_anchor=(0.81, 0.5),
        frameon=True
    )

    fig.subplots_adjust(
        right=0.79,
        wspace=0.32
    )

    output_path = ROOT / "figure2.png"

    plt.savefig(
        output_path,
        dpi=300,
        bbox_inches="tight"
    )

    print("Figure saved:", output_path)

    plt.close()


# =========================================================
# 9. 主程序
# =========================================================

def main():

    print("Device:", DEVICE)

    baseline_model = load_model(
        BASELINE_CKPT,
        family="gpt2",
        n_layer=12
    )

    loop_model = load_model(
        LOOP_CKPT,
        family="gpt2_loop",
        n_layer=1
    )

    # 生成一批统一的测试任务
    xs, ys = generate_test_data()

    # -------------------------
    # Experiment 1
    # -------------------------

    print("\nEvaluating loop extrapolation...")

    loop_errors = evaluate_loop_extrapolation(
        loop_model,
        xs,
        ys
    )

    # -------------------------
    # Experiment 2
    # -------------------------

    print("\nEvaluating in-context performance...")

    right_results = {
        "Least squares": [],
        "Looped transformer": [],
        "Transformer": [],
    }

    for k in range(MAX_CONTEXT + 1):

        print(f"Evaluating context size: {k}")

        # Least Squares
        ls_error = evaluate_least_squares(
            xs, ys, k
        )

        # Looped Transformer
        loop_error = evaluate_model_at_k(
            loop_model,
            xs,
            ys,
            k,
            is_looped=True,
            n_loops=LOOP_RIGHT_STEPS
        )

        # Standard Transformer
        baseline_error = evaluate_model_at_k(
            baseline_model,
            xs,
            ys,
            k,
            is_looped=False
        )

        right_results["Least squares"].append(ls_error)
        right_results["Looped transformer"].append(loop_error)
        right_results["Transformer"].append(baseline_error)

    # -------------------------
    # Plot
    # -------------------------

    plot_results(
        loop_errors,
        right_results
    )


if __name__ == "__main__":
    main()
