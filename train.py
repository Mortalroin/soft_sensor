import os

import numpy as np
import torch
import torch.nn as nn
from torch.optim import Adam
from torch.optim.lr_scheduler import ReduceLROnPlateau

from model import PureTemporalModel, SAMGCN
from utils import (
    EarlyStopping,
    compute_metrics,
    plot_adjacency_heatmap,
    plot_loss_curve,
    plot_prediction_curve,
    save_checkpoint,
)


def _normalize_graph_matrix(matrix):
    matrix = np.asarray(matrix, dtype=np.float32)
    matrix = np.nan_to_num(matrix, nan=0.0, posinf=0.0, neginf=0.0)
    matrix = np.clip(matrix, a_min=0.0, a_max=None)
    np.fill_diagonal(matrix, np.maximum(np.diag(matrix), 1e-6))
    row_sum = matrix.sum(axis=1, keepdims=True)
    row_sum[row_sum == 0] = 1.0
    matrix = matrix / row_sum
    return matrix


def _collect_train_array(train_loader):
    seq_x = train_loader.dataset.x.detach().cpu().numpy()
    return seq_x


def build_fixed_graph_from_loader(train_loader, graph_source, num_features):
    if graph_source == "identity":
        return np.eye(num_features, dtype=np.float32)

    seq_x = _collect_train_array(train_loader)  # [B, T, N]
    flat_x = seq_x.reshape(-1, seq_x.shape[-1])

    if graph_source == "pearson":
        corr = np.corrcoef(flat_x, rowvar=False)
        return _normalize_graph_matrix(np.abs(corr))

    if graph_source == "lagged_corr":
        lagged = np.zeros((num_features, num_features), dtype=np.float32)
        for i in range(num_features):
            for j in range(num_features):
                x_prev = seq_x[:, :-1, i].reshape(-1)
                x_next = seq_x[:, 1:, j].reshape(-1)
                if x_prev.std() < 1e-8 or x_next.std() < 1e-8:
                    value = 0.0
                else:
                    value = np.corrcoef(x_prev, x_next)[0, 1]
                lagged[i, j] = abs(value)
        return _normalize_graph_matrix(lagged)

    if graph_source == "granger":
        scores = np.zeros((num_features, num_features), dtype=np.float32)
        ones = np.ones((seq_x.shape[0] * (seq_x.shape[1] - 1), 1), dtype=np.float32)
        for target_idx in range(num_features):
            y = seq_x[:, 1:, target_idx].reshape(-1, 1)
            y_lag = seq_x[:, :-1, target_idx].reshape(-1, 1)
            x_base = np.concatenate([ones, y_lag], axis=1)
            beta_base, *_ = np.linalg.lstsq(x_base, y, rcond=None)
            resid_base = y - x_base @ beta_base
            sse_base = float(np.sum(resid_base ** 2) + 1e-8)

            for source_idx in range(num_features):
                x_src = seq_x[:, :-1, source_idx].reshape(-1, 1)
                x_full = np.concatenate([ones, y_lag, x_src], axis=1)
                beta_full, *_ = np.linalg.lstsq(x_full, y, rcond=None)
                resid_full = y - x_full @ beta_full
                sse_full = float(np.sum(resid_full ** 2) + 1e-8)
                score = max(0.0, (sse_base - sse_full) / sse_base)
                scores[source_idx, target_idx] = score
        return _normalize_graph_matrix(scores)

    raise ValueError(f"Unsupported graph_source: {graph_source}")


def build_default_causal_prior(num_features, device):
    causal_prior = torch.eye(num_features, device=device)
    causal_prior = 0.9 * causal_prior + 0.1 / num_features
    causal_prior = causal_prior / (causal_prior.sum(dim=-1, keepdim=True) + 1e-8)
    return causal_prior



def load_causal_prior(config, device):
    if config.get("causal_prior_matrix") is not None:
        prior = config["causal_prior_matrix"]
        if isinstance(prior, np.ndarray):
            prior = torch.tensor(prior, dtype=torch.float32, device=device)
        elif isinstance(prior, torch.Tensor):
            prior = prior.to(device=device, dtype=torch.float32)
        else:
            raise TypeError("causal_prior_matrix must be a numpy.ndarray or torch.Tensor")
    else:
        prior = build_default_causal_prior(config["num_features"], device)

    prior = torch.clamp(prior, min=0.0)
    prior = prior / (prior.sum(dim=-1, keepdim=True) + 1e-8)
    return prior



def train_one_epoch(
    model,
    dataloader,
    optimizer,
    criterion,
    device,
    lambda_sparse,
    lambda_causal,
    lambda_graph_reg,
    lambda_diff,
    temperature,
    causal_prior,
    target_loss_weights=None,
):
    model.train()
    total_loss = 0.0
    total_pred_loss = 0.0
    total_sparse_loss = 0.0
    total_causal_loss = 0.0
    total_graph_reg_loss = 0.0
    total_diff_loss = 0.0

    for batch_x, batch_y in dataloader:
        batch_x = batch_x.to(device)
        batch_y = batch_y.to(device)

        optimizer.zero_grad()

        pred, adj = model(
            batch_x,
            temperature=temperature,
            causal_prior=causal_prior,
        )
        aux_losses = model.get_aux_losses() if hasattr(model, "get_aux_losses") else {}

        if target_loss_weights is not None:
            mse_per_target = (pred - batch_y) ** 2
            pred_loss = torch.mean(mse_per_target * target_loss_weights.view(1, -1))
        else:
            pred_loss = criterion(pred, batch_y)
        diff_loss = torch.zeros(1, device=device, dtype=pred_loss.dtype).squeeze(0)
        if lambda_diff > 0 and batch_x.size(1) >= 2:
            target_diff = batch_y - batch_x[:, -1, : batch_y.size(1)]
            pred_diff = pred - batch_x[:, -1, : batch_y.size(1)]
            if target_loss_weights is not None:
                diff_mse = (pred_diff - target_diff) ** 2
                diff_loss = torch.mean(diff_mse * target_loss_weights.view(1, -1))
            else:
                diff_loss = criterion(pred_diff, target_diff)
        if adj is None:
            sparse_loss = torch.zeros(1, device=device, dtype=pred_loss.dtype).squeeze(0)
            causal_loss = torch.zeros(1, device=device, dtype=pred_loss.dtype).squeeze(0)
        elif causal_prior is None:
            sparse_loss = torch.mean(torch.abs(adj))
            causal_loss = torch.zeros(1, device=device, dtype=pred_loss.dtype).squeeze(0)
        else:
            sparse_loss = torch.mean(torch.abs(adj))
            causal_loss = torch.mean(torch.abs(adj - causal_prior.unsqueeze(0)))
        graph_reg_loss = aux_losses.get(
            "graph_reg_loss",
            torch.zeros(1, device=device, dtype=pred_loss.dtype).squeeze(0),
        )

        loss = (
            pred_loss
            + lambda_sparse * sparse_loss
            + lambda_causal * causal_loss
            + lambda_graph_reg * graph_reg_loss
            + lambda_diff * diff_loss
        )
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
        optimizer.step()

        total_loss += loss.item()
        total_pred_loss += pred_loss.item()
        total_sparse_loss += sparse_loss.item()
        total_causal_loss += float(causal_loss.item())
        total_graph_reg_loss += float(graph_reg_loss.item())
        total_diff_loss += float(diff_loss.item())

    num_batches = len(dataloader)
    return {
        "loss": total_loss / num_batches,
        "pred_loss": total_pred_loss / num_batches,
        "sparse_loss": total_sparse_loss / num_batches,
        "causal_loss": total_causal_loss / num_batches,
        "graph_reg_loss": total_graph_reg_loss / num_batches,
        "diff_loss": total_diff_loss / num_batches,
    }



def evaluate(
    model,
    dataloader,
    criterion,
    scaler_y,
    device,
    causal_prior=None,
    temperature=0.05,
    target_names=None,
    target_loss_weights=None,
):
    if len(dataloader) == 0:
        raise ValueError("Dataloader is empty. Please check seq_len and split sizes.")

    model.eval()
    total_loss = 0.0
    preds_list = []
    targets_list = []
    adj_list = []

    with torch.no_grad():
        for batch_x, batch_y in dataloader:
            batch_x = batch_x.to(device)
            batch_y = batch_y.to(device)

            pred, adj = model(
                batch_x,
                temperature=temperature,
                causal_prior=causal_prior,
            )

            if target_loss_weights is not None:
                mse_per_target = (pred - batch_y) ** 2
                loss = torch.mean(mse_per_target * target_loss_weights.view(1, -1))
            else:
                loss = criterion(pred, batch_y)
            total_loss += loss.item()

            preds_list.append(pred.cpu().numpy())
            targets_list.append(batch_y.cpu().numpy())
            if adj is not None:
                adj_list.append(adj.cpu().numpy())

    preds = np.concatenate(preds_list, axis=0)
    targets = np.concatenate(targets_list, axis=0)

    if scaler_y is not None:
        preds_real = scaler_y.inverse_transform(preds)
        targets_real = scaler_y.inverse_transform(targets)
    else:
        preds_real = preds
        targets_real = targets

    metrics = compute_metrics(targets_real, preds_real, target_names=target_names)
    mean_adj = None
    if adj_list:
        mean_adj = np.mean(np.concatenate(adj_list, axis=0), axis=0)

    return total_loss / len(dataloader), metrics, preds_real, targets_real, mean_adj



def build_model(config, num_features):
    if config.get("pipeline_type", "samgcn") == "pure_temporal":
        return PureTemporalModel(
            input_dim=num_features,
            hidden_dim=config["hidden_dim"],
            output_dim=config["num_targets"],
            model_type=config["model_type"],
            num_layers=config.get("num_layers", 2),
            dropout=config["dropout"],
            use_feature_attention=config.get("use_feature_attention", False),
            feature_attention_mode=config.get("feature_attention_mode", "softmax"),
            feature_gate_init=config.get("feature_gate_init", 0.1),
            num_targets=config["num_targets"],
            lag_kernel_size=config.get("lag_kernel_size", 3),
            target_head_mode=config.get("target_head_mode", "shared"),
            temporal_pooling_mode=config.get("temporal_pooling_mode", "attention"),
            use_conv_stem=config.get("use_conv_stem", False),
            conv_stem_kernel_size=config.get("conv_stem_kernel_size", 3),
        )

    fixed_graph_matrix = None
    if config.get("graph_source", "learned") != "learned":
        fixed_graph = config.get("fixed_graph_matrix")
        if fixed_graph is None:
            raise ValueError("fixed_graph_matrix is required when graph_source is not 'learned'")
        fixed_graph_matrix = torch.tensor(fixed_graph, dtype=torch.float32)

    return SAMGCN(
        num_nodes=num_features,
        seq_len=config["seq_len"],
        hidden_dim=config["hidden_dim"],
        num_hyperedges=config["num_hyperedges"],
        dropout=config["dropout"],
        output_dim=config["num_targets"],
        use_dynamic_graph=config["use_dynamic_graph"],
        use_hypergraph=config["use_hypergraph"],
        use_spatial=config["use_spatial"],
        model_type=config["model_type"],
        num_layers=config.get("num_layers", 2),
        causal_blend_alpha=config.get("causal_blend_alpha", 0.0),
        use_feature_attention=config.get("use_feature_attention", False),
        graph_integration_mode=config.get("graph_integration_mode", "heavy"),
        graph_fusion_init_alpha=config.get("graph_fusion_init_alpha", 0.1),
        graph_source=config.get("graph_source", "learned"),
        fixed_graph_matrix=fixed_graph_matrix,
        feature_attention_mode=config.get("feature_attention_mode", "softmax"),
        feature_gate_init=config.get("feature_gate_init", 0.1),
        num_targets=config["num_targets"],
        lag_kernel_size=config.get("lag_kernel_size", 3),
        temporal_pooling_mode=config.get("temporal_pooling_mode", "attention"),
    )



def format_metrics(metrics):
    base = f"RMSE: {metrics['rmse']:.6f}, MAE: {metrics['mae']:.6f}, R2: {metrics['r2']:.6f}"
    per_target = []
    for key in sorted(metrics.keys()):
        if key.startswith("r2_"):
            suffix = key[3:]
            per_target.append(
                f"{suffix} -> RMSE: {metrics[f'rmse_{suffix}']:.6f}, "
                f"MAE: {metrics[f'mae_{suffix}']:.6f}, "
                f"R2: {metrics[key]:.6f}"
            )
    if per_target:
        return base + " | " + " | ".join(per_target)
    return base



def fit(config, train_loader, val_loader, test_loader, scaler_y):
    device = config["device"]
    if config.get("pipeline_type", "samgcn") == "samgcn" and config.get("graph_source", "learned") != "learned":
        config["fixed_graph_matrix"] = build_fixed_graph_from_loader(
            train_loader=train_loader,
            graph_source=config["graph_source"],
            num_features=config["num_features"],
        )
    model = build_model(config, config["num_features"]).to(device)
    use_causal_prior = config.get("use_causal_prior", True) and config.get("pipeline_type", "samgcn") == "samgcn"
    causal_prior = load_causal_prior(config, device) if use_causal_prior else None
    target_names = config.get("target_cols")

    criterion = nn.MSELoss()
    target_loss_weights = None
    if config.get("target_loss_weights") is not None:
        target_loss_weights = torch.tensor(
            config["target_loss_weights"],
            dtype=torch.float32,
            device=device,
        )
    optimizer = Adam(
        model.parameters(),
        lr=config["lr"],
        weight_decay=config["weight_decay"],
    )
    scheduler = ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=0.5,
        patience=8,
    )
    early_stopping = EarlyStopping(
        patience=config["early_stopping_patience"],
        min_delta=1e-6,
    )

    history = {
        "train_loss": [],
        "train_pred_loss": [],
        "train_sparse_loss": [],
        "train_causal_loss": [],
        "train_graph_reg_loss": [],
        "train_diff_loss": [],
        "val_loss": [],
        "val_rmse": [],
        "val_mae": [],
        "val_r2": [],
        "lr": [],
    }

    best_val_loss = float("inf")
    best_ckpt_path = os.path.join(config["checkpoint_dir"], config["model_name"] + ".pt")

    for epoch in range(config["epochs"]):
        temperature = max(
            config["min_temperature"],
            config["init_temperature"] * np.exp(-config["temperature_decay"] * epoch),
        )

        train_stat = train_one_epoch(
            model=model,
            dataloader=train_loader,
            optimizer=optimizer,
            criterion=criterion,
            device=device,
            lambda_sparse=config["lambda_sparse"],
            lambda_causal=config["lambda_causal"],
            lambda_graph_reg=config.get("lambda_graph_reg", 0.0),
            lambda_diff=config.get("lambda_diff", 0.0),
            temperature=temperature,
            causal_prior=causal_prior,
            target_loss_weights=target_loss_weights,
        )

        val_loss, val_metrics, _, _, _ = evaluate(
            model=model,
            dataloader=val_loader,
            criterion=criterion,
            scaler_y=scaler_y,
            device=device,
            causal_prior=causal_prior,
            temperature=0.05,
            target_names=target_names,
            target_loss_weights=target_loss_weights,
        )

        scheduler.step(val_loss)

        history["train_loss"].append(train_stat["loss"])
        history["train_pred_loss"].append(train_stat["pred_loss"])
        history["train_sparse_loss"].append(train_stat["sparse_loss"])
        history["train_causal_loss"].append(train_stat["causal_loss"])
        history["train_graph_reg_loss"].append(train_stat["graph_reg_loss"])
        history["train_diff_loss"].append(train_stat["diff_loss"])
        history["val_loss"].append(val_loss)
        history["val_rmse"].append(val_metrics["rmse"])
        history["val_mae"].append(val_metrics["mae"])
        history["val_r2"].append(val_metrics["r2"])

        current_lr = optimizer.param_groups[0]["lr"]
        history["lr"].append(current_lr)

        print(
            f"Epoch [{epoch + 1:03d}/{config['epochs']}], "
            f"Train Loss: {train_stat['loss']:.6f}, "
            f"Pred: {train_stat['pred_loss']:.6f}, "
            f"Sparse: {train_stat['sparse_loss']:.6f}, "
            f"Causal: {train_stat['causal_loss']:.6f}, "
            f"GraphReg: {train_stat['graph_reg_loss']:.6f}, "
            f"Diff: {train_stat['diff_loss']:.6f}, "
            f"Val Loss: {val_loss:.6f}, "
            f"{format_metrics(val_metrics)}, "
            f"Temp: {temperature:.4f}, "
            f"LR: {current_lr:.6e}"
        )

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            save_checkpoint(model, best_ckpt_path)

        if early_stopping.step(val_loss):
            print("Early stopping triggered. Training stopped early.")
            break

    model.load_state_dict(torch.load(best_ckpt_path, map_location=device, weights_only=True))

    test_loss, test_metrics, preds_real, targets_real, mean_adj = evaluate(
        model=model,
        dataloader=test_loader,
        criterion=criterion,
        scaler_y=scaler_y,
        device=device,
        causal_prior=causal_prior,
        temperature=0.05,
        target_names=target_names,
        target_loss_weights=target_loss_weights,
    )

    print("\n=== Test Result ===")
    print(f"Test Loss: {test_loss:.6f}")
    print(format_metrics(test_metrics))

    plot_loss_curve(
        history,
        os.path.join(config["figure_dir"], f"{config['model_name']}_loss.png"),
    )
    plot_prediction_curve(
        targets_real,
        preds_real,
        os.path.join(config["figure_dir"], f"{config['model_name']}_pred.png"),
        target_names=target_names,
    )
    if mean_adj is not None:
        plot_adjacency_heatmap(
            mean_adj,
            os.path.join(config["figure_dir"], f"{config['model_name']}_adj.png"),
        )

    return {
        "model": model,
        "history": history,
        "test_loss": float(test_loss),
        "test_metrics": test_metrics,
        "preds_real": preds_real,
        "targets_real": targets_real,
        "mean_adj": mean_adj,
        "best_ckpt_path": best_ckpt_path,
        "causal_prior": None if causal_prior is None else causal_prior.detach().cpu().numpy(),
    }
