"""Compare regression models on the same in-context examples and test points."""

import random
import re
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import yaml

from models import build_model
from tasks import get_task_sampler


ROOT = Path(__file__).resolve().parents[1]
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

N_PROMPTS = 1280
BATCH_SIZE = 64
MAX_LOOPS = 100
N_BOOTSTRAP = 1000

# 权重与训练时保存的 config.yaml 放在同一目录。
BASELINE_CKPT = (
    ROOT / "results2/linear_regression_baseline/1209163612-LR_baseline-ffc7/model_99999.pt"
)
LOOP_CKPT = (
    ROOT / "results2/linear_regression_loop/1209221952-LR_loop_L1_ends{30}_T{15}-1d08/model_99999.pt"
)
# 仅用于线性回归。设为 None 可恢复原来的单层循环外推与上下文评估。
MIDDLE_LOOP_CKPT = (
    ROOT / "results2/linear_regression_middle_loop/1213102555-LR_middle_loop-65d6/model_99999.pt"
)


def read_config(checkpoint_path, *families):
    path = checkpoint_path.with_name("config.yaml")
    with path.open(encoding="utf-8") as f:
        config = yaml.safe_load(f)
    if config["model"]["family"] not in families:
        raise ValueError(f"{path}: expected model.family in {families}")
    return config


def load_model(checkpoint_path, config):
    model = build_model(SimpleNamespace(**config["model"]))
    checkpoint = torch.load(str(checkpoint_path), map_location="cpu")
    state_dict = checkpoint.get("model", checkpoint.get("model_state_dict", checkpoint))
    state_dict = {
        re.sub(r"^(?:(?:module|_orig_mod)\.)+", "", key): value
        for key, value in state_dict.items()
    }

    # PyTorch 1.x 保存显式因果掩码，2.x 的 SDPA 在注意力计算中生成该掩码。
    for i, block in enumerate(model._backbone.transformer.h):
        key = f"_backbone.transformer.h.{i}.attn.bias"
        if block.attn.flash:
            state_dict.pop(key, None)
        else:
            state_dict.setdefault(key, block.attn.bias)

    model.load_state_dict(state_dict)
    print(f"Loaded {config['model']['family']}: {sum(p.numel() for p in model.parameters()):,} parameters")
    return model.to(DEVICE).eval()


def generate_test_data(task_name, n_dims, n_points, sparsity):
    random.seed(456)
    torch.manual_seed(456)
    sampler = get_task_sampler(
        task_name=task_name,
        batch_size=N_PROMPTS,
        n_points=n_points,
        n_dims=n_dims,
        n_dims_truncated=n_dims,
        device=torch.device("cpu"),
        sparsity=sparsity,
    )
    task = sampler()
    print("Test data:", task.xs.shape, task.ys.shape)
    return task.xs.float(), task.ys.float()


@torch.no_grad()
def evaluate_loop_extrapolation(model, xs, ys):
    # 使用全部上下文，记录每一轮在最后一个测试点上的归一化平方误差。
    errors = []
    for xb, yb in zip(xs.split(BATCH_SIZE), ys.split(BATCH_SIZE)):
        xb, yb = xb.to(DEVICE), yb.to(DEVICE)
        predictions = model(xb, yb, 0, MAX_LOOPS)
        pred = torch.stack([p[:, -1] for p in predictions], dim=1)
        errors.append((pred - yb[:, -1:]).square().cpu())
    return torch.cat(errors).mean(dim=0).numpy() / xs.size(-1)


@torch.no_grad()
def evaluate_model_at_k(model, xs, ys, k, n_loops=None):
    # k 改变时保持测试点不变，所有模型共用完全相同的样本。
    errors = []
    for xb, yb in zip(xs.split(BATCH_SIZE), ys.split(BATCH_SIZE)):
        xb = torch.cat([xb[:, :k], xb[:, -1:]], dim=1).to(DEVICE)
        yb = torch.cat([yb[:, :k], yb[:, -1:]], dim=1).to(DEVICE)
        if n_loops is None:
            pred = model(xb, yb)
        else:
            pred = model(xb, yb, n_loops - 1, n_loops)[-1]
        errors.append((pred[:, -1] - yb[:, -1]).square().cpu())
    return torch.cat(errors).numpy() / xs.size(-1)


def evaluate_nearest_neighbors(xs, ys, k):
    # 与 Figures_ReLU2NN.ipynb 中的 3-NN 一致，样本不足时使用全部已有样本。
    if k == 0:
        pred = torch.zeros_like(ys[:, -1])
    else:
        distances = (xs[:, :k] - xs[:, -1:]).square().sum(dim=-1)
        indices = distances.topk(min(k, 3), largest=False).indices
        pred = ys[:, :k].gather(1, indices).mean(dim=1)
    return (pred - ys[:, -1]).square().numpy() / xs.size(-1)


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
        pred = torch.bmm(x_test, w_hat).flatten()

    error = (pred - y_test).square() / xs.size(-1)
    return error.cpu().numpy()


def bootstrap_ci(errors, seed=42):
    errors = np.asarray(errors)
    rng = np.random.RandomState(seed)
    indices = rng.randint(0, len(errors), size=(N_BOOTSTRAP, len(errors)))
    bootstrap_means = errors[indices].mean(axis=1)
    lower, upper = np.percentile(bootstrap_means, [5, 95])
    return errors.mean(), lower, upper


def plot_results(loop_errors, right_results, task_name, n_loops, middle_loops=None):
    import matplotlib.pyplot as plt

    plt.rcParams["font.family"] = "serif"
    is_relu = task_name == "relu_2nn_regression"
    task_label = "ReLU 2NN" if is_relu else "Linear regression"
    if loop_errors is None:
        fig, right = plt.subplots(figsize=(7.5, 4.8))
        output_path = ROOT / f"{task_name}_in_context_comparison.png"
    else:
        fig, (left, right) = plt.subplots(1, 2, figsize=(11, 4))
        output_path = ROOT / ("figure2_relu_2nn.png" if is_relu else "figure2.png")
        iterations = np.arange(1, len(loop_errors) + 1)
        left.plot(iterations, np.maximum(loop_errors, 1e-8), color="#b20d3a", linewidth=2)
        left.axvline(n_loops, color="#636363", linestyle=":", label=f"Training limit ({n_loops})")
        if is_relu:
            left.set_ylim(bottom=0)
        else:
            left.set_yscale("log")
        left.set(title=f"{task_label} · Loop extrapolation", xlabel="Loop iterations",
                 ylabel="Normalized squared error", xlim=(0, len(loop_errors)))
        left.legend(loc="upper right")

    styles = {
        "Least squares": ("#626262", ":"),
        "3-Nearest Neighbors": ("#767676", "-"),
        "Transformer": ("#4654b5", "--"),
        "Looped Transformer": ("#b20d3a", "-"),
        "Middle Loop Transformer": ("#00836b", "-."),
    }
    labels = {"Looped Transformer": f"Looped Transformer ({n_loops} loops)"}
    if middle_loops is not None:
        labels["Middle Loop Transformer"] = f"Middle Loop Transformer ({middle_loops} loops)"
    max_context = len(right_results["Transformer"]) - 1
    contexts = np.arange(max_context + 1)
    for name, error_list in right_results.items():
        stats = np.array([
            bootstrap_ci(err, seed=42 + i)
            for i, err in enumerate(error_list)
        ])
        mean, lower, upper = stats.T
        color, style = styles[name]
        right.plot(contexts, mean, color=color, linewidth=2, label=labels.get(name, name),
                   linestyle=style)
        right.fill_between(contexts, lower, upper, color=color, alpha=0.15)

    right.set(title=f"{task_label} · In-context performance",
              xlabel="In-context examples", ylabel="Normalized squared error",
              xlim=(0, max_context), ylim=(0, None))
    right.legend()
    fig.tight_layout(pad=1.5, w_pad=3)

    fig.savefig(output_path, dpi=300)
    print("Figure saved:", output_path)
    plt.close(fig)


def main():
    baseline = read_config(BASELINE_CKPT, "gpt2")
    loop = read_config(LOOP_CKPT, "gpt2_loop")
    training = loop["training"]
    task_name = training["task_name"]
    n_dims = loop["model"]["n_dims"]
    n_points = training["curriculum"]["points"]["end"]
    n_loops = training["curriculum"]["loops"]["end"]
    sparsity = training.get("sparsity", 100)
    middle = None
    middle_loops = None
    if task_name == "relu_2nn_regression":
        if baseline["training"].get("sparsity", 100) != sparsity:
            raise ValueError("ReLU checkpoints must use the same sparsity.")
        reference_name, reference = "3-Nearest Neighbors", evaluate_nearest_neighbors
    elif task_name == "linear_regression":
        reference_name, reference = "Least squares", evaluate_least_squares
        if MIDDLE_LOOP_CKPT is not None:
            middle = read_config(MIDDLE_LOOP_CKPT, "gpt2_middle_loop")
            middle_loops = middle["training"]["curriculum"]["loops"]["end"]
    else:
        raise ValueError(f"Unsupported task: {task_name}")

    checkpoints = {
        "Transformer": (BASELINE_CKPT, baseline, None),
        "Looped Transformer": (LOOP_CKPT, loop, n_loops),
    }
    if middle is not None:
        checkpoints["Middle Loop Transformer"] = (MIDDLE_LOOP_CKPT, middle, middle_loops)

    print(f"Device: {DEVICE}, task: {task_name}, max context: {n_points - 1}")
    models = {}
    for name, (path, config, loops) in checkpoints.items():
        if (config["training"]["task_name"] != task_name or
                config["model"]["n_dims"] != n_dims or
                config["training"]["curriculum"]["points"]["end"] != n_points):
            raise ValueError(f"{path}: task, input dimension and number of points must match {LOOP_CKPT}")
        if loops is not None:
            print(f"{name}: {loops} loops")
        models[name] = (load_model(path, config), loops)

    xs, ys = generate_test_data(task_name, n_dims, n_points, sparsity)

    loop_errors = None
    if middle is None:
        print("\nEvaluating loop extrapolation...")
        loop_errors = evaluate_loop_extrapolation(models["Looped Transformer"][0], xs, ys)

    print("\nEvaluating in-context performance...")
    results = {name: [] for name in (reference_name, *models)}
    for k in range(n_points):
        print(f"Evaluating context size: {k}/{n_points - 1}")
        results[reference_name].append(reference(xs, ys, k))
        for name, (model, loops) in models.items():
            results[name].append(evaluate_model_at_k(model, xs, ys, k, loops))

    plot_results(loop_errors, results, task_name, n_loops, middle_loops)


if __name__ == "__main__":
    main()
