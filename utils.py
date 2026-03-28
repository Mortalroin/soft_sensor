import json
import os
import random

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


def _to_jsonable(obj):
    if isinstance(obj, dict):
        return {key: _to_jsonable(value) for key, value in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_jsonable(item) for item in obj]
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, np.generic):
        return obj.item()
    if isinstance(obj, torch.Tensor):
        return obj.detach().cpu().tolist()
    return obj



def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False



def ensure_dir(path):
    if path and not os.path.exists(path):
        os.makedirs(path, exist_ok=True)



def compute_metrics(y_true, y_pred, target_names=None):
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)

    if y_true.shape != y_pred.shape:
        raise ValueError(f"y_true and y_pred must have the same shape, got {y_true.shape} vs {y_pred.shape}")

    if y_true.ndim == 1:
        y_true = y_true.reshape(-1, 1)
        y_pred = y_pred.reshape(-1, 1)

    num_targets = y_true.shape[1]
    if target_names is None:
        target_names = [f"y{i + 1}" for i in range(num_targets)]

    metrics = {
        "rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "r2": float(r2_score(y_true, y_pred, multioutput="uniform_average")),
    }

    for index, name in enumerate(target_names):
        metrics[f"rmse_{name}"] = float(np.sqrt(mean_squared_error(y_true[:, index], y_pred[:, index])))
        metrics[f"mae_{name}"] = float(mean_absolute_error(y_true[:, index], y_pred[:, index]))
        metrics[f"r2_{name}"] = float(r2_score(y_true[:, index], y_pred[:, index]))

    return metrics


class EarlyStopping:
    def __init__(self, patience=20, min_delta=1e-6):
        self.patience = patience
        self.min_delta = min_delta
        self.best_score = None
        self.counter = 0
        self.should_stop = False

    def step(self, val_loss):
        score = -val_loss

        if self.best_score is None:
            self.best_score = score
            return False

        if score < self.best_score + self.min_delta:
            self.counter += 1
            if self.counter >= self.patience:
                self.should_stop = True
                return True
        else:
            self.best_score = score
            self.counter = 0

        return False



def save_checkpoint(model, path):
    ensure_dir(os.path.dirname(path))
    torch.save(model.state_dict(), path)



def load_checkpoint(model, path, device):
    state_dict = torch.load(path, map_location=device)
    model.load_state_dict(state_dict)
    return model



def save_json(obj, path):
    ensure_dir(os.path.dirname(path))
    with open(path, "w", encoding="utf-8") as file:
        json.dump(_to_jsonable(obj), file, ensure_ascii=False, indent=2)



def plot_loss_curve(history, save_path):
    ensure_dir(os.path.dirname(save_path))

    plt.figure(figsize=(8, 5))
    plt.plot(history["train_loss"], label="Train Loss")
    plt.plot(history["val_loss"], label="Val Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Training and Validation Loss")
    plt.legend()
    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close()



def plot_prediction_curve(y_true, y_pred, save_path, max_points=300, target_names=None):
    ensure_dir(os.path.dirname(save_path))

    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)

    if y_true.ndim == 1:
        y_true = y_true.reshape(-1, 1)
        y_pred = y_pred.reshape(-1, 1)

    n = min(len(y_true), max_points)
    num_targets = y_true.shape[1]
    if target_names is None:
        target_names = [f"y{i + 1}" for i in range(num_targets)]

    fig, axes = plt.subplots(num_targets, 1, figsize=(10, 4 * num_targets), squeeze=False)
    for idx, ax in enumerate(axes.flatten()):
        ax.plot(y_true[:n, idx], label=f"True {target_names[idx]}")
        ax.plot(y_pred[:n, idx], label=f"Pred {target_names[idx]}", linestyle="--")
        ax.set_xlabel("Sample")
        ax.set_ylabel(target_names[idx])
        ax.set_title(f"Prediction vs True ({target_names[idx]})")
        ax.legend()

    fig.tight_layout()
    fig.savefig(save_path, dpi=300)
    plt.close(fig)



def plot_adjacency_heatmap(adj_matrix, save_path):
    ensure_dir(os.path.dirname(save_path))

    plt.figure(figsize=(6, 5))
    plt.imshow(adj_matrix, aspect="auto")
    plt.colorbar()
    plt.title("Learned Adjacency Matrix")
    plt.xlabel("Node")
    plt.ylabel("Node")
    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close()
