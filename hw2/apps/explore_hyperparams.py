"""
Staged hyperparameter exploration for MLPResNet on MNIST.

Runs 4 sequential stages, each narrowing down the config used by the next:
  1. Optimizer: identity + its own params (momentum/betas), then lr, then weight_decay
  2. Model: drop_prob, norm layer, hidden_dim, num_blocks
  3. epochs, batch_size
  4. transforms                                (reported, not picked)

No parallelization. Kept as fast as reasonably possible given the config counts
below by using a small "probe" epoch count and a small model for stages 1-2
(relative comparisons don't need a fully-trained model), and by picking the
*cheapest* config that's within a small tolerance of the best one seen for
cost-sensitive dimensions (epochs, hidden_dim, num_blocks, batch_size), instead
of always taking the outright best (diminishing returns).

Run from anywhere: `python apps/explore_hyperparams.py`
"""
import os
import sys
import time

_APPS_DIR = os.path.dirname(os.path.abspath(__file__))
_ROOT_DIR = os.path.dirname(_APPS_DIR)
sys.path.insert(0, os.path.join(_ROOT_DIR, "python"))
sys.path.insert(0, _APPS_DIR)

import needle as ndl
import needle.nn as nn
from mlp_resnet import train_mnist

DATA_DIR = os.path.join(_ROOT_DIR, "data")

# ---- probe settings used for stages 1-2 (fast, relative comparisons) ----
PROBE_EPOCHS = 2
PROBE_BATCH = 500
PROBE_HIDDEN = 64
PROBE_BLOCKS = 2


# --------------------------------------------------------------------------- #
# small utilities: progress bar, timing, result bookkeeping, selection rules
# --------------------------------------------------------------------------- #

def progress_bar(i, n, width=30):
    filled = int(width * i / n)
    return "[" + "#" * filled + "-" * (width - filled) + f"] {i}/{n}"


def run_once(name, **kwargs):
    """Run train_mnist with the given kwargs, time it, return a result record."""
    kwargs.setdefault("data_dir", DATA_DIR)
    t0 = time.time()
    train_error, train_loss, test_error, test_loss = train_mnist(**kwargs)
    elapsed = time.time() - t0
    record = {
        "name": name,
        "kwargs": kwargs,
        "train_error": float(train_error),
        "train_loss": float(train_loss),
        "test_error": float(test_error),
        "test_loss": float(test_loss),
        "elapsed": elapsed,
    }
    print(
        f"  -> {name}: test_error={test_error:.4f} test_loss={test_loss:.4f} "
        f"train_error={train_error:.4f} ({elapsed:.1f}s)"
    )
    return record


def run_stage(stage_num, total_stages, title, configs):
    """configs: list of (name, kwargs) pairs. Runs each, printing a progress bar."""
    print(f"\n{'=' * 70}")
    print(f"STAGE {stage_num}/{total_stages}: {title}")
    print(f"{'=' * 70}")
    results = []
    for i, (name, kwargs) in enumerate(configs, 1):
        print(f"{progress_bar(i - 1, len(configs))} running: {name}")
        results.append(run_once(name, **kwargs))
    return results


def pick_best(results, metric="test_error"):
    return min(results, key=lambda r: r[metric])


def pick_with_diminishing_returns(results, cost_key, metric="test_error", rel_tol=0.02, abs_tol=0.003):
    """
    Among `results` (each must carry results[i]["kwargs"][cost_key]), pick the
    CHEAPEST one whose metric is within rel_tol (relative) or abs_tol (absolute)
    of the best metric seen across all of them. This implements "good enough,
    don't pay for marginal gains."
    """
    best_metric = min(r[metric] for r in results)
    threshold = min(best_metric * (1 + rel_tol), best_metric + abs_tol)
    candidates = sorted(results, key=lambda r: r["kwargs"][cost_key])
    for r in candidates:
        if r[metric] <= threshold:
            return r
    return pick_best(results, metric)


def print_choice(label, record):
    print(f"\n>>> Chosen {label}: {record['name']}  "
          f"(test_error={record['test_error']:.4f}, test_loss={record['test_loss']:.4f})")


def print_table(results):
    print(f"\n{'name':<45}{'test_error':>12}{'test_loss':>12}{'time(s)':>10}")
    for r in results:
        print(f"{r['name']:<45}{r['test_error']:>12.4f}{r['test_loss']:>12.4f}{r['elapsed']:>10.1f}")


# --------------------------------------------------------------------------- #
# main exploration
# --------------------------------------------------------------------------- #

def main():
    overall_t0 = time.time()
    base = dict(
        hidden_dim=PROBE_HIDDEN,
        num_blocks=PROBE_BLOCKS,
        batch_size=PROBE_BATCH,
        epochs=PROBE_EPOCHS,
        norm=nn.BatchNorm1d,
        drop_prob=0.1,
        lr=0.001,
        weight_decay=0.0,
        optimizer=ndl.optim.Adam,
    )

    # ===================================================================== #
    # STAGE 1: Optimizer -- identity + its own params, then lr, then weight_decay
    # ===================================================================== #
    print(f"\n{'#' * 70}")
    print("STAGE 1/4: Optimizer (identity+params, then lr, then weight_decay)")
    print(f"{'#' * 70}")

    identity_configs = [
        ("SGD lr=0.003", {**base, "optimizer": ndl.optim.SGD, "lr": 0.003}),
        ("SGD lr=0.01", {**base, "optimizer": ndl.optim.SGD, "lr": 0.01}),
        ("SGD lr=0.03", {**base, "optimizer": ndl.optim.SGD, "lr": 0.03}),
        ("SGD lr=0.01 momentum=0.9", {**base, "optimizer": ndl.optim.SGD, "lr": 0.01, "momentum": 0.9}),
        ("SGD lr=0.03 momentum=0.9", {**base, "optimizer": ndl.optim.SGD, "lr": 0.03, "momentum": 0.9}),
        ("SGD lr=0.1 momentum=0.9", {**base, "optimizer": ndl.optim.SGD, "lr": 0.1, "momentum": 0.9}),
        ("SGD lr=0.1 momentum=0.95", {**base, "optimizer": ndl.optim.SGD, "lr": 0.1, "momentum": 0.95}),
        ("Adam lr=0.0003", {**base, "optimizer": ndl.optim.Adam, "lr": 0.0003}),
        ("Adam lr=0.001 (defaults)", {**base, "optimizer": ndl.optim.Adam, "lr": 0.001}),
        ("Adam lr=0.003", {**base, "optimizer": ndl.optim.Adam, "lr": 0.003}),
        ("Adam lr=0.01", {**base, "optimizer": ndl.optim.Adam, "lr": 0.01}),
        ("Adam lr=0.001 beta1=0.8", {**base, "optimizer": ndl.optim.Adam, "lr": 0.001, "beta1": 0.8}),
        ("Adam lr=0.001 beta1=0.95", {**base, "optimizer": ndl.optim.Adam, "lr": 0.001, "beta1": 0.95}),
        ("Adam lr=0.001 beta2=0.99", {**base, "optimizer": ndl.optim.Adam, "lr": 0.001, "beta2": 0.99}),
    ]
    identity_results = run_stage(1, 4, "  optimizer identity + params", identity_configs)
    print_table(identity_results)
    best_identity = pick_best(identity_results)
    print_choice("optimizer identity", best_identity)

    best_optimizer = best_identity["kwargs"]["optimizer"]
    carried_optimizer_kwargs = {
        k: v for k, v in best_identity["kwargs"].items()
        if k in ("momentum", "beta1", "beta2", "eps")
    }
    running = {**base, "optimizer": best_optimizer, **carried_optimizer_kwargs}

    # refine lr around the winner
    center_lr = best_identity["kwargs"]["lr"]
    lr_values = sorted({round(center_lr * m, 6) for m in (0.3, 0.5, 1.0, 2.0, 3.0, 5.0)})
    lr_configs = [(f"lr={v}", {**running, "lr": v}) for v in lr_values]
    lr_results = run_stage(1, 4, "  lr refinement", lr_configs)
    print_table(lr_results)
    best_lr = pick_best(lr_results)
    print_choice("lr", best_lr)
    running["lr"] = best_lr["kwargs"]["lr"]

    # refine weight_decay
    wd_values = [0.0, 1e-5, 1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2]
    wd_configs = [(f"weight_decay={v}", {**running, "weight_decay": v}) for v in wd_values]
    wd_results = run_stage(1, 4, "  weight_decay refinement", wd_configs)
    print_table(wd_results)
    best_wd = pick_best(wd_results)
    print_choice("weight_decay", best_wd)
    running["weight_decay"] = best_wd["kwargs"]["weight_decay"]

    # ===================================================================== #
    # STAGE 2: Model -- drop_prob, norm, hidden_dim, num_blocks
    # ===================================================================== #
    print(f"\n{'#' * 70}")
    print("STAGE 2/4: Model (drop_prob, norm, hidden_dim, num_blocks)")
    print(f"{'#' * 70}")

    drop_configs = [(f"drop_prob={v}", {**running, "drop_prob": v})
                     for v in [0.0, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5]]
    drop_results = run_stage(2, 4, "  drop_prob", drop_configs)
    print_table(drop_results)
    best_drop = pick_best(drop_results)
    print_choice("drop_prob", best_drop)
    running["drop_prob"] = best_drop["kwargs"]["drop_prob"]

    norm_configs = [(f"norm={v.__name__}", {**running, "norm": v})
                     for v in [nn.BatchNorm1d, nn.LayerNorm1d]]
    norm_results = run_stage(2, 4, "  norm", norm_configs)
    print_table(norm_results)
    best_norm = pick_best(norm_results)
    print_choice("norm", best_norm)
    running["norm"] = best_norm["kwargs"]["norm"]

    hd_configs = [(f"hidden_dim={v}", {**running, "hidden_dim": v})
                  for v in [16, 32, 64, 128, 256, 512]]
    hd_results = run_stage(2, 4, "  hidden_dim (cost-aware)", hd_configs)
    print_table(hd_results)
    best_hd = pick_with_diminishing_returns(hd_results, cost_key="hidden_dim")
    print_choice("hidden_dim (diminishing returns)", best_hd)
    running["hidden_dim"] = best_hd["kwargs"]["hidden_dim"]

    nb_configs = [(f"num_blocks={v}", {**running, "num_blocks": v})
                  for v in [1, 2, 3, 4, 5, 6]]
    nb_results = run_stage(2, 4, "  num_blocks (cost-aware)", nb_configs)
    print_table(nb_results)
    best_nb = pick_with_diminishing_returns(nb_results, cost_key="num_blocks")
    print_choice("num_blocks (diminishing returns)", best_nb)
    running["num_blocks"] = best_nb["kwargs"]["num_blocks"]

    # ===================================================================== #
    # STAGE 3: epochs, batch_size
    # ===================================================================== #
    print(f"\n{'#' * 70}")
    print("STAGE 3/4: epochs, batch_size (cost-aware)")
    print(f"{'#' * 70}")

    ep_configs = [(f"epochs={v}", {**running, "epochs": v})
                  for v in [1, 2, 3, 5, 8, 12, 18, 25]]
    ep_results = run_stage(3, 4, "  epochs", ep_configs)
    print_table(ep_results)
    best_ep = pick_with_diminishing_returns(ep_results, cost_key="epochs", rel_tol=0.02, abs_tol=0.002)
    print_choice("epochs (diminishing returns)", best_ep)
    running["epochs"] = best_ep["kwargs"]["epochs"]

    bs_configs = [(f"batch_size={v}", {**running, "batch_size": v})
                  for v in [50, 100, 200, 500, 1000, 2000]]
    bs_results = run_stage(3, 4, "  batch_size", bs_configs)
    print_table(bs_results)
    # larger batch = faster wall-clock (fewer python-level iterations per epoch),
    # so treat *larger* batch_size as *cheaper* by sorting on -batch_size
    for r in bs_results:
        r["kwargs"]["_neg_batch_cost"] = -r["kwargs"]["batch_size"]
    best_bs = pick_with_diminishing_returns(bs_results, cost_key="_neg_batch_cost", rel_tol=0.02, abs_tol=0.002)
    print_choice("batch_size (diminishing returns, prefers larger/faster)", best_bs)
    running["batch_size"] = best_bs["kwargs"]["batch_size"]

    # ===================================================================== #
    # STAGE 4: transforms (report only)
    # ===================================================================== #
    print(f"\n{'#' * 70}")
    print("STAGE 4/4: transforms (reporting all -- no selection)")
    print(f"{'#' * 70}")

    transform_configs = [
        ("no transform", {**running, "train_transforms": None}),
        ("RandomFlipHorizontal(p=0.3)", {**running, "train_transforms": [ndl.data.RandomFlipHorizontal(0.3)]}),
        ("RandomFlipHorizontal(p=0.5)", {**running, "train_transforms": [ndl.data.RandomFlipHorizontal(0.5)]}),
        ("RandomFlipHorizontal(p=0.7)", {**running, "train_transforms": [ndl.data.RandomFlipHorizontal(0.7)]}),
        ("RandomCrop(2)", {**running, "train_transforms": [ndl.data.RandomCrop(2)]}),
        ("RandomCrop(3)", {**running, "train_transforms": [ndl.data.RandomCrop(3)]}),
        ("RandomCrop(5)", {**running, "train_transforms": [ndl.data.RandomCrop(5)]}),
        ("RandomCrop(3) + Flip(0.5)",
         {**running, "train_transforms": [ndl.data.RandomCrop(3), ndl.data.RandomFlipHorizontal(0.5)]}),
        ("RandomCrop(5) + Flip(0.5)",
         {**running, "train_transforms": [ndl.data.RandomCrop(5), ndl.data.RandomFlipHorizontal(0.5)]}),
    ]
    transform_results = run_stage(4, 4, "  transforms", transform_configs)
    print_table(transform_results)

    # ===================================================================== #
    # final summary
    # ===================================================================== #
    total_time = time.time() - overall_t0
    print(f"\n{'=' * 70}")
    print("FINAL CHOSEN CONFIG (before transforms, which were only reported)")
    print(f"{'=' * 70}")
    for k in ("optimizer", "lr", "weight_decay", "drop_prob", "norm",
              "hidden_dim", "num_blocks", "epochs", "batch_size"):
        print(f"  {k:<15} = {running[k]}")
    for k, v in carried_optimizer_kwargs.items():
        print(f"  {k:<15} = {v}  (optimizer-specific)")
    print(f"\nTotal exploration time: {total_time / 60:.1f} min")


if __name__ == "__main__":
    main()
