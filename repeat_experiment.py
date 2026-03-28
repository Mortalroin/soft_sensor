import argparse
import copy
import os

import numpy as np
import torch

from data_loader import SoftSensorDataProcessor
from train import fit
from utils import ensure_dir, save_json, set_seed


def parse_args():
    parser = argparse.ArgumentParser(description="Repeat one experiment across multiple seeds and summarize results")

    parser.add_argument("--dataset_name", type=str, required=True, choices=["debutanizer", "sru"])
    parser.add_argument("--data_path", type=str, required=True)
    parser.add_argument("--pipeline_type", type=str, default="pure_temporal", choices=["samgcn", "pure_temporal"])
    parser.add_argument("--graph_integration_mode", type=str, default="heavy", choices=["heavy", "residual", "late_fusion", "regularizer"])
    parser.add_argument("--graph_source", type=str, default="learned", choices=["learned", "identity", "pearson", "lagged_corr", "granger"])
    parser.add_argument("--model_type", type=str, default="transformer", choices=["transformer", "tcn", "lstm", "gru"])

    parser.add_argument("--seq_len", type=int, default=10)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight_decay", type=float, default=1e-5)
    parser.add_argument("--hidden_dim", type=int, default=32)
    parser.add_argument("--num_layers", type=int, default=1)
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
    parser.add_argument("--early_stopping_patience", type=int, default=20)

    parser.add_argument("--init_temperature", type=float, default=2.0)
    parser.add_argument("--min_temperature", type=float, default=0.05)
    parser.add_argument("--temperature_decay", type=float, default=0.03)

    parser.add_argument("--checkpoint_dir", type=str, default="checkpoints")
    parser.add_argument("--figure_dir", type=str, default="figures")
    parser.add_argument("--result_dir", type=str, default="results")
    parser.add_argument("--experiment_name", type=str, required=True)

    parser.add_argument("--scale_data", dest="scale_data", action="store_true")
    parser.add_argument("--disable_scale_data", dest="scale_data", action="store_false")
    parser.set_defaults(scale_data=True)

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

    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 52, 62])

    return parser.parse_args()


def build_base_config(args, info, seed):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return {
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
        "causal_blend_alpha": args.causal_blend_alpha,
        "graph_fusion_init_alpha": args.graph_fusion_init_alpha,
        "train_ratio": args.train_ratio,
        "val_ratio": args.val_ratio,
        "seed": seed,
        "early_stopping_patience": args.early_stopping_patience,
        "init_temperature": args.init_temperature,
        "min_temperature": args.min_temperature,
        "temperature_decay": args.temperature_decay,
        "checkpoint_dir": args.checkpoint_dir,
        "figure_dir": args.figure_dir,
        "result_dir": args.result_dir,
        "model_name": f"{args.experiment_name}_seed{seed}",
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
        "model_type": args.model_type,
        "scale_data": args.scale_data,
    }


def summarize_runs(run_results):
    metric_keys = sorted(run_results[0]["test_metrics"].keys())
    summary = {}
    for key in metric_keys:
        values = np.array([run["test_metrics"][key] for run in run_results], dtype=float)
        summary[key] = {
            "mean": float(values.mean()),
            "std": float(values.std(ddof=0)),
        }
    return summary


def main():
    args = parse_args()

    ensure_dir(args.checkpoint_dir)
    ensure_dir(args.figure_dir)
    ensure_dir(args.result_dir)

    all_runs = []

    for seed in args.seeds:
        print(f"\n========== Running seed {seed} ==========")
        set_seed(seed)

        processor = SoftSensorDataProcessor(
            seq_len=args.seq_len,
            train_ratio=args.train_ratio,
            val_ratio=args.val_ratio,
            batch_size=args.batch_size,
            random_seed=seed,
            scale_data=args.scale_data,
        )

        train_loader, val_loader, test_loader, scaler_y, info = processor.get_loaders(
            args.data_path,
            args.dataset_name,
        )

        config = build_base_config(args, info, seed)
        result = fit(
            config=config,
            train_loader=train_loader,
            val_loader=val_loader,
            test_loader=test_loader,
            scaler_y=scaler_y,
        )

        all_runs.append(
            {
                "seed": seed,
                "config": {k: str(v) if k == "device" else v for k, v in config.items()},
                "test_loss": result["test_loss"],
                "test_metrics": result["test_metrics"],
                "best_ckpt_path": result["best_ckpt_path"],
            }
        )

    summary = summarize_runs(all_runs)
    output = {
        "experiment_name": args.experiment_name,
        "dataset_name": args.dataset_name,
        "seeds": args.seeds,
        "runs": all_runs,
        "summary": summary,
    }

    save_path = os.path.join(args.result_dir, f"{args.experiment_name}_repeat_summary.json")
    save_json(output, save_path)

    print("\n========== Repeat Summary ==========")
    for metric_name, metric_value in summary.items():
        print(f"{metric_name}: mean={metric_value['mean']:.6f}, std={metric_value['std']:.6f}")
    print(f"\nSaved summary to: {save_path}")


if __name__ == "__main__":
    main()
