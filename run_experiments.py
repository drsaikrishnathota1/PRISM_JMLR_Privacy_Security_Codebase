
from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Tuple, List

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.datasets import load_breast_cancer, load_digits, make_classification
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, roc_auc_score, log_loss
from sklearn.linear_model import LogisticRegression
from scipy.special import expit

RESULTS_DIR = Path("results")
FIGURES_DIR = Path("figures")
RESULTS_DIR.mkdir(exist_ok=True)
FIGURES_DIR.mkdir(exist_ok=True)


@dataclass
class DatasetBundle:
    name: str
    X_train: np.ndarray
    y_train: np.ndarray
    X_test: np.ndarray
    y_test: np.ndarray


def load_dataset(name: str, seed: int) -> DatasetBundle:
    """Load public or synthetic tabular classification datasets."""
    if name == "breast_cancer":
        data = load_breast_cancer()
        X, y = data.data, data.target
    elif name == "digits_binary":
        data = load_digits()
        mask = (data.target == 3) | (data.target == 8)
        X, y = data.data[mask], (data.target[mask] == 8).astype(int)
    elif name == "synthetic_cyber":
        X, y = make_classification(
            n_samples=3600,
            n_features=32,
            n_informative=14,
            n_redundant=6,
            n_clusters_per_class=3,
            class_sep=1.15,
            flip_y=0.025,
            random_state=seed,
        )
    else:
        raise ValueError(f"Unknown dataset: {name}")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.35, random_state=seed, stratify=y
    )
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)
    return DatasetBundle(name, X_train.astype(float), y_train.astype(int), X_test.astype(float), y_test.astype(int))


def poison_labels(y: np.ndarray, rate: float, rng: np.random.Generator) -> np.ndarray:
    yp = y.copy()
    n = len(y)
    k = int(rate * n)
    idx = rng.choice(n, size=k, replace=False)
    yp[idx] = 1 - yp[idx]
    return yp


def sigmoid_loss(X: np.ndarray, y: np.ndarray, w: np.ndarray, b: float) -> np.ndarray:
    z = X @ w + b
    p = np.clip(expit(z), 1e-7, 1 - 1e-7)
    return -(y * np.log(p) + (1 - y) * np.log(1 - p))


def predict_proba(X: np.ndarray, w: np.ndarray, b: float) -> np.ndarray:
    return expit(X @ w + b)


def fit_sgd(
    X: np.ndarray,
    y: np.ndarray,
    seed: int,
    method: str,
    epochs: int = 90,
    lr: float = 0.055,
    l2: float = 1e-3,
    batch_size: int = 64,
    clip_norm: float = 1.0,
    noise_multiplier: float = 0.0,
    influence_temperature: float = 1.0,
    trim_fraction: float = 0.10,
) -> Tuple[np.ndarray, float, List[float]]:
    """
    Train logistic regression with several robust/privacy variants.

    Methods:
    - ERM: standard empirical risk minimization.
    - DP-SGD: gradient clipping and Gaussian noise.
    - Trimmed-ERM: removes high-loss mini-batch examples.
    - PRISM-Guard: influence/loss-weighted gradient with clipping and mild noise.
    """
    rng = np.random.default_rng(seed)
    n, d = X.shape
    w = rng.normal(0, 0.01, size=d)
    b = 0.0
    history = []

    for epoch in range(epochs):
        perm = rng.permutation(n)
        for start in range(0, n, batch_size):
            idx = perm[start:start + batch_size]
            xb, yb = X[idx], y[idx]
            p = predict_proba(xb, w, b)
            err = p - yb
            per_grad_w = err[:, None] * xb + l2 * w.reshape(1, -1)
            per_grad_b = err

            if method == "Trimmed-ERM":
                losses = sigmoid_loss(xb, yb, w, b)
                keep = np.argsort(losses)[:max(2, int((1 - trim_fraction) * len(losses)))]
                per_grad_w = per_grad_w[keep]
                per_grad_b = per_grad_b[keep]

            if method in {"DP-SGD", "PRISM-Guard"}:
                norms = np.linalg.norm(per_grad_w, axis=1) + 1e-12
                factors = np.minimum(1.0, clip_norm / norms)
                per_grad_w = per_grad_w * factors[:, None]
                per_grad_b = per_grad_b * factors

            if method == "PRISM-Guard":
                # Approximate influence weighting:
                # high-loss / high-gradient-norm examples are downweighted smoothly,
                # reducing sensitivity to poisoned examples and privacy leakage.
                losses = sigmoid_loss(xb, yb, w, b)
                centered = losses - np.median(losses)
                weights = 1.0 / (1.0 + np.exp(centered / max(1e-6, influence_temperature)))
                weights = np.clip(weights, 0.15, 1.0)
                if len(weights) == len(per_grad_b):
                    per_grad_w = per_grad_w * weights[:, None]
                    per_grad_b = per_grad_b * weights

            grad_w = per_grad_w.mean(axis=0)
            grad_b = float(per_grad_b.mean())

            if method in {"DP-SGD", "PRISM-Guard"} and noise_multiplier > 0:
                grad_w += rng.normal(0, noise_multiplier * clip_norm / max(1, len(per_grad_w)), size=d)
                grad_b += float(rng.normal(0, noise_multiplier * clip_norm / max(1, len(per_grad_b))))

            w -= lr * grad_w
            b -= lr * grad_b

        history.append(float(sigmoid_loss(X, y, w, b).mean()))
    return w, b, history


def fit_baseline_sklearn(X, y, seed) -> Tuple[np.ndarray, float, List[float]]:
    clf = LogisticRegression(max_iter=1000, random_state=seed)
    clf.fit(X, y)
    return clf.coef_.ravel(), float(clf.intercept_[0]), [float(log_loss(y, clf.predict_proba(X)[:, 1]))]


def membership_inference_auc(
    train_losses: np.ndarray,
    test_losses: np.ndarray
) -> float:
    """
    Loss-threshold membership inference:
    members tend to have lower loss, so attack score is negative loss.
    """
    labels = np.concatenate([np.ones_like(train_losses), np.zeros_like(test_losses)])
    scores = -np.concatenate([train_losses, test_losses])
    try:
        return float(roc_auc_score(labels, scores))
    except ValueError:
        return 0.5


def evaluate_model(X_train, y_train, X_test, y_test, w, b) -> Dict[str, float]:
    train_p = predict_proba(X_train, w, b)
    test_p = predict_proba(X_test, w, b)
    train_pred = (train_p >= 0.5).astype(int)
    test_pred = (test_p >= 0.5).astype(int)

    train_losses = sigmoid_loss(X_train, y_train, w, b)
    test_losses = sigmoid_loss(X_test, y_test, w, b)

    return {
        "train_accuracy": float(accuracy_score(y_train, train_pred)),
        "test_accuracy": float(accuracy_score(y_test, test_pred)),
        "test_log_loss": float(sigmoid_loss(X_test, y_test, w, b).mean()),
        "membership_auc": membership_inference_auc(train_losses, test_losses),
        "generalization_gap": float(abs(accuracy_score(y_train, train_pred) - accuracy_score(y_test, test_pred))),
    }


def run_single(dataset_name: str, seed: int, poison_rate: float, method: str, noise_multiplier: float) -> Dict:
    rng = np.random.default_rng(seed)
    data = load_dataset(dataset_name, seed)
    y_poison = poison_labels(data.y_train, poison_rate, rng)

    t0 = time.time()
    if method == "Sklearn-LR":
        w, b, history = fit_baseline_sklearn(data.X_train, y_poison, seed)
    else:
        w, b, history = fit_sgd(
            data.X_train,
            y_poison,
            seed=seed,
            method=method,
            noise_multiplier=noise_multiplier,
            clip_norm=1.0,
            influence_temperature=0.65 if method == "PRISM-Guard" else 1.0,
        )
    runtime = time.time() - t0
    metrics = evaluate_model(data.X_train, data.y_train, data.X_test, data.y_test, w, b)

    # Clean-label reference on poisoned train labels can be misleading; evaluate against original clean labels.
    metrics.update({
        "dataset": dataset_name,
        "seed": seed,
        "poison_rate": poison_rate,
        "method": method,
        "noise_multiplier": noise_multiplier,
        "runtime_sec": runtime,
        "final_train_loss": float(history[-1]),
        "history": history,
    })
    return metrics


def plot_summary(summary: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(8, 5))
    order = summary.sort_values("test_accuracy_mean", ascending=False)
    ax.bar(order["method"], order["test_accuracy_mean"], yerr=order["test_accuracy_std"], capsize=4)
    ax.set_ylabel("Test accuracy")
    ax.set_title("Utility comparison across methods")
    ax.tick_params(axis="x", rotation=25)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "accuracy_robustness_tradeoff.png", dpi=300)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 5))
    order = summary.sort_values("membership_auc_mean", ascending=True)
    ax.bar(order["method"], order["membership_auc_mean"], yerr=order["membership_auc_std"], capsize=4)
    ax.axhline(0.5, linestyle="--", linewidth=1)
    ax.set_ylabel("Membership inference attack AUC")
    ax.set_title("Privacy risk comparison; lower is better")
    ax.tick_params(axis="x", rotation=25)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "membership_inference_auc.png", dpi=300)
    plt.close(fig)


def plot_sweeps(poisoning: pd.DataFrame, privacy: pd.DataFrame, convergence: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(8, 5))
    for method, df in poisoning.groupby("method"):
        curve = df.groupby("poison_rate")["test_accuracy"].mean().reset_index()
        ax.plot(curve["poison_rate"], curve["test_accuracy"], marker="o", label=method)
    ax.set_xlabel("Label-poisoning rate")
    ax.set_ylabel("Test accuracy")
    ax.set_title("Robustness under label poisoning")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "poisoning_sweep.png", dpi=300)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 5))
    sub = privacy[privacy["method"].isin(["DP-SGD", "PRISM-Guard"])]
    for method, df in sub.groupby("method"):
        curve = df.groupby("noise_multiplier")[["test_accuracy", "membership_auc"]].mean().reset_index()
        ax.plot(curve["membership_auc"], curve["test_accuracy"], marker="o", label=method)
    ax.set_xlabel("Membership inference attack AUC")
    ax.set_ylabel("Test accuracy")
    ax.set_title("Privacy-utility tradeoff")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "privacy_utility_tradeoff.png", dpi=300)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 5))
    for method, df in convergence.groupby("method"):
        c = df.groupby("epoch")["loss"].mean().reset_index()
        ax.plot(c["epoch"], c["loss"], label=method)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Training loss")
    ax.set_title("Convergence behavior")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "convergence_loss.png", dpi=300)
    plt.close(fig)


def main() -> None:
    datasets = ["breast_cancer", "digits_binary", "synthetic_cyber"]
    methods = ["Sklearn-LR", "ERM", "Trimmed-ERM", "DP-SGD", "PRISM-Guard"]
    seeds = list(range(30, 40))
    poison_rates = [0.0, 0.05, 0.10, 0.20]
    noise_grid = [0.0, 0.15, 0.30, 0.60]

    all_rows = []
    conv_rows = []

    # Core comparison.
    for dataset in datasets:
        for seed in seeds:
            for method in methods:
                nm = 0.30 if method in {"DP-SGD", "PRISM-Guard"} else 0.0
                out = run_single(dataset, seed, poison_rate=0.10, method=method, noise_multiplier=nm)
                hist = out.pop("history")
                all_rows.append(out)
                for epoch, loss in enumerate(hist):
                    conv_rows.append({"dataset": dataset, "seed": seed, "method": method, "epoch": epoch, "loss": loss})

    all_runs = pd.DataFrame(all_rows)
    convergence = pd.DataFrame(conv_rows)

    summary = all_runs.groupby("method").agg(
        test_accuracy_mean=("test_accuracy", "mean"),
        test_accuracy_std=("test_accuracy", "std"),
        membership_auc_mean=("membership_auc", "mean"),
        membership_auc_std=("membership_auc", "std"),
        test_log_loss_mean=("test_log_loss", "mean"),
        generalization_gap_mean=("generalization_gap", "mean"),
        runtime_sec_mean=("runtime_sec", "mean"),
    ).reset_index()

    # Poisoning sweep.
    poison_rows = []
    for dataset in datasets:
        for seed in seeds[:6]:
            for pr in poison_rates:
                for method in methods:
                    nm = 0.30 if method in {"DP-SGD", "PRISM-Guard"} else 0.0
                    out = run_single(dataset, seed + 100, poison_rate=pr, method=method, noise_multiplier=nm)
                    out.pop("history")
                    poison_rows.append(out)
    poisoning = pd.DataFrame(poison_rows)

    # Privacy-noise sweep.
    privacy_rows = []
    for dataset in datasets:
        for seed in seeds[:6]:
            for nm in noise_grid:
                for method in ["DP-SGD", "PRISM-Guard"]:
                    out = run_single(dataset, seed + 200, poison_rate=0.10, method=method, noise_multiplier=nm)
                    out.pop("history")
                    privacy_rows.append(out)
    privacy = pd.DataFrame(privacy_rows)

    all_runs.to_csv(RESULTS_DIR / "all_runs.csv", index=False)
    summary.to_csv(RESULTS_DIR / "results_summary.csv", index=False)
    poisoning.to_csv(RESULTS_DIR / "poisoning_sweep.csv", index=False)
    privacy.to_csv(RESULTS_DIR / "privacy_sweep.csv", index=False)
    convergence.to_csv(RESULTS_DIR / "convergence_history.csv", index=False)

    plot_summary(summary)
    plot_sweeps(poisoning, privacy, convergence)

    print("Experiment complete.")
    print(summary.sort_values("test_accuracy_mean", ascending=False).to_string(index=False))


if __name__ == "__main__":
    main()
