import argparse
import os
import torch

from data_loader import SoftSensorDataProcessor
from train import fit
from utils import ensure_dir, save_json, set_seed


def parse_args():
    parser = argparse.ArgumentParser(description="SAMGCN for soft sensor regression")

    parser.add_argument("--dataset_name", type=str, default="debutanizer", choices=["debutanizer", "sru"])
    parser.add_argument("--data_path", type=str, default="data/Debutanizer_Data.txt")
    parser.add_argument("--pipeline_type", type=str, default="samgcn", choices=["samgcn", "pure_temporal"])
    parser.add_argument("--graph_integration_mode", type=str, default="heavy", choices=["heavy", "residual", "late_fusion", "regularizer"])
    parser.add_argument("--graph_source", type=str, default="learned", choices=["learned", "identity", "pearson", "lagged_corr", "granger"])

    parser.add_argument("--model_type", type=str, choices=["transformer", "tcn", "lstm", "gru"], default="transformer")
    parser.add_argument("--seq_len", type=int, default=10)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight_decay", type=float, default=1e-5)
    parser.add_argument("--hidden_dim", type=int, default=64)
    parser.add_argument("--num_layers", type=int, default=2)
    parser.add_argument("--num_hyperedges", type=int, default=16)
    parser.add_argument("--dropout", type=float, default=0.1)

    parser.add_argument("--lambda_sparse", type=float, default=1e-5)
    parser.add_argument("--lambda_causal", type=float, default=0.0)
    parser.add_argument("--lambda_graph_reg", type=float, default=0.0)
    parser.add_argument("--lambda_diff", type=float, default=0.0)
    parser.add_argument("--causal_blend_alpha", type=float, default=0.0)
    parser.add_argument("--graph_fusion_init_alpha", type=float, default=0.1)

    parser.add_argument("--train_ratio", type=float, default=0.7)
    parser.add_argument("--val_ratio", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--early_stopping_patience", type=int, default=20)

    parser.add_argument("--init_temperature", type=float, default=2.0)
    parser.add_argument("--min_temperature", type=float, default=0.05)
    parser.add_argument("--temperature_decay", type=float, default=0.03)

    parser.add_argument("--checkpoint_dir", type=str, default="checkpoints")
    parser.add_argument("--figure_dir", type=str, default="figures")
    parser.add_argument("--result_dir", type=str, default="results")
    parser.add_argument("--model_name", type=str, default="samgcn")

    parser.add_argument("--use_dynamic_graph", dest="use_dynamic_graph", action="store_true")
    parser.add_argument("--disable_dynamic_graph", dest="use_dynamic_graph", action="store_false")
    parser.set_defaults(use_dynamic_graph=True)

    parser.add_argument("--use_hypergraph", dest="use_hypergraph", action="store_true")
    parser.add_argument("--disable_hypergraph", dest="use_hypergraph", action="store_false")
    parser.set_defaults(use_hypergraph=True)

    parser.add_argument("--use_spatial", dest="use_spatial", action="store_true")
    parser.add_argument("--disable_spatial", dest="use_spatial", action="store_false")
    parser.set_defaults(use_spatial=True)

    parser.add_argument("--use_causal_prior", dest="use_causal_prior", action="store_true")
    parser.add_argument("--disable_causal_prior", dest="use_causal_prior", action="store_false")
    parser.set_defaults(use_causal_prior=True)

    parser.add_argument("--use_feature_attention", dest="use_feature_attention", action="store_true")
    parser.add_argument("--disable_feature_attention", dest="use_feature_attention", action="store_false")
    parser.set_defaults(use_feature_attention=False)
    parser.add_argument("--feature_attention_mode", type=str, default="softmax", choices=["softmax", "residual", "target_specific", "lag_aware"])
    parser.add_argument("--feature_gate_init", type=float, default=0.1)
    parser.add_argument("--lag_kernel_size", type=int, default=3)
    parser.add_argument("--target_head_mode", type=str, default="shared", choices=["shared", "target_adapter"])
    parser.add_argument("--target_loss_weights", type=float, nargs="*", default=None)
    parser.add_argument("--temporal_pooling_mode", type=str, default="attention", choices=["attention", "last", "max"])
    parser.add_argument("--use_conv_stem", dest="use_conv_stem", action="store_true")
    parser.add_argument("--disable_conv_stem", dest="use_conv_stem", action="store_false")
    parser.set_defaults(use_conv_stem=False)
    parser.add_argument("--conv_stem_kernel_size", type=int, default=3)

    parser.add_argument("--scale_data", dest="scale_data", action="store_true")
    parser.add_argument("--disable_scale_data", dest="scale_data", action="store_false")
    parser.set_defaults(scale_data=True)

    args = parser.parse_args()

    if args.seq_len <= 0:
        raise ValueError("seq_len must be positive")
    if args.hidden_dim <= 0:
        raise ValueError("hidden_dim must be positive")
    if args.num_layers <= 0:
        raise ValueError("num_layers must be positive")
    if args.batch_size <= 0:
        raise ValueError("batch_size must be positive")
    if args.epochs <= 0:
        raise ValueError("epochs must be positive")
    if args.train_ratio <= 0 or args.val_ratio < 0 or args.train_ratio + args.val_ratio >= 1:
        raise ValueError("train_ratio and val_ratio must satisfy: train_ratio > 0, val_ratio >= 0, train_ratio + val_ratio < 1")
    if args.target_loss_weights is not None and len(args.target_loss_weights) not in (0, 1, 2):
        raise ValueError("target_loss_weights must contain either 1 or 2 values for current datasets")
    if args.target_loss_weights is not None and len(args.target_loss_weights) == 0:
        args.target_loss_weights = None

    return args


def print_data_info(info):
    print("\n=== Data Info ===")
    ordered_keys = [
        "dataset_name",
        "file_path",
        "file_type",
        "feature_cols",
        "target_cols",
        "num_features",
        "num_targets",
        "raw_train_rows",
        "raw_val_rows",
        "raw_test_rows",
        "train_size",
        "val_size",
        "test_size",
        "scale_data",
    ]
    for key in ordered_keys:
        if key in info:
            print(f"{key}: {info[key]}")



def main():
    args = parse_args()
    set_seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    ensure_dir(args.checkpoint_dir)
    ensure_dir(args.figure_dir)
    ensure_dir(args.result_dir)

    processor = SoftSensorDataProcessor(
        seq_len=args.seq_len,
        train_ratio=args.train_ratio,
        val_ratio=args.val_ratio,
        batch_size=args.batch_size,
        random_seed=args.seed,
        scale_data=args.scale_data,
    )

    train_loader, val_loader, test_loader, scaler_y, info = processor.get_loaders(
        args.data_path,
        args.dataset_name,
    )

    print_data_info(info)

    config = {
        "data_path": args.data_path,
        "dataset_name": args.dataset_name,
        "pipeline_type": args.pipeline_type,
        "graph_integration_mode": args.graph_integration_mode,
        "graph_source": args.graph_source,
        "seq_len": args.seq_len,
        "batch_size": args.batch_size,
        "epochs": args.epochs,
        "lr": args.lr,
        "weight_decay": args.weight_decay,
        "hidden_dim": args.hidden_dim,
        "num_layers": args.num_layers,
        "num_hyperedges": args.num_hyperedges,
        "dropout": args.dropout,
        "lambda_sparse": args.lambda_sparse,
        "lambda_causal": args.lambda_causal,
        "lambda_graph_reg": args.lambda_graph_reg,
        "lambda_diff": args.lambda_diff,
        "train_ratio": args.train_ratio,
        "val_ratio": args.val_ratio,
        "seed": args.seed,
        "early_stopping_patience": args.early_stopping_patience,
        "init_temperature": args.init_temperature,
        "min_temperature": args.min_temperature,
        "temperature_decay": args.temperature_decay,
        "checkpoint_dir": args.checkpoint_dir,
        "figure_dir": args.figure_dir,
        "result_dir": args.result_dir,
        "model_name": args.model_name,
        "device": device,
        "num_features": info["num_features"],
        "num_targets": info["num_targets"],
        "feature_cols": info["feature_cols"],
        "target_cols": info["target_cols"],
        "use_dynamic_graph": args.use_dynamic_graph,
        "use_hypergraph": args.use_hypergraph,
        "use_spatial": args.use_spatial,
        "use_causal_prior": args.use_causal_prior,
        "use_feature_attention": args.use_feature_attention,
        "feature_attention_mode": args.feature_attention_mode,
        "feature_gate_init": args.feature_gate_init,
        "lag_kernel_size": args.lag_kernel_size,
        "target_head_mode": args.target_head_mode,
        "target_loss_weights": args.target_loss_weights,
        "temporal_pooling_mode": args.temporal_pooling_mode,
        "use_conv_stem": args.use_conv_stem,
        "conv_stem_kernel_size": args.conv_stem_kernel_size,
        "causal_blend_alpha": args.causal_blend_alpha,
        "graph_fusion_init_alpha": args.graph_fusion_init_alpha,
        "model_type": args.model_type,
        "scale_data": args.scale_data,
    }

    result = fit(
        config=config,
        train_loader=train_loader,
        val_loader=val_loader,
        test_loader=test_loader,
        scaler_y=scaler_y,
    )

    save_json(
        {
            "config": {k: str(v) if k == "device" else v for k, v in config.items()},
            "data_info": info,
            "test_loss": result["test_loss"],
            "test_metrics": result["test_metrics"],
        },
        os.path.join(args.result_dir, f"{args.model_name}_result.json"),
    )

    print("\nTraining finished. Results saved successfully.")


if __name__ == "__main__":
    main()
