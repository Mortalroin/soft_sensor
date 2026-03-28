import copy
import os
import torch

from data_loader import SoftSensorDataProcessor
from train import fit
from utils import set_seed, ensure_dir, save_json


def get_base_config():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    config = {
        "data_path": "data/Debutanizer_Data.txt",
        "dataset_name": "debutanizer",

        "seq_len": 10,
        "batch_size": 64,
        "epochs": 200,
        "lr": 1e-3,
        "weight_decay": 1e-5,
        "hidden_dim": 64,
        "num_layers": 2,
        "num_hyperedges": 16,
        "dropout": 0.1,

        "lambda_sparse": 1e-5,
        "lambda_causal": 0.0,
        "causal_blend_alpha": 0.0,
        "use_causal_prior": True,

        "train_ratio": 0.7,
        "val_ratio": 0.15,
        "seed": 42,
        "early_stopping_patience": 20,

        "init_temperature": 2.0,
        "min_temperature": 0.05,
        "temperature_decay": 0.03,

        "checkpoint_dir": "checkpoints",
        "figure_dir": "figures",
        "result_dir": "results",

        "model_name": "samgcn_full",
        "device": device,

        "use_dynamic_graph": True,
        "use_hypergraph": True,
        "use_spatial": True,
        "model_type": "transformer",
    }
    return config



def run_single_experiment(base_config, exp_name, switches,
                          train_loader, val_loader, test_loader, scaler_y, info):
    config = copy.deepcopy(base_config)
    config.update(switches)
    config["model_name"] = exp_name

    config["num_features"] = info["num_features"]
    config["num_targets"] = info["num_targets"]
    config["feature_cols"] = info["feature_cols"]
    config["target_cols"] = info["target_cols"]

    print(f"\n========== Running {exp_name} ==========")
    print(
        f"model_type={config['model_type']}, "
        f"dynamic={config['use_dynamic_graph']}, "
        f"hyper={config['use_hypergraph']}, "
        f"spatial={config['use_spatial']}"
    )

    result = fit(
        config=config,
        train_loader=train_loader,
        val_loader=val_loader,
        test_loader=test_loader,
        scaler_y=scaler_y,
    )

    return {
        "experiment": exp_name,
        "model_type": config["model_type"],
        "use_dynamic_graph": config["use_dynamic_graph"],
        "use_hypergraph": config["use_hypergraph"],
        "use_spatial": config["use_spatial"],
        "rmse": result["test_metrics"]["rmse"],
        "mae": result["test_metrics"]["mae"],
        "r2": result["test_metrics"]["r2"],
    }



def main():
    base_config = get_base_config()
    set_seed(base_config["seed"])

    ensure_dir(base_config["checkpoint_dir"])
    ensure_dir(base_config["figure_dir"])
    ensure_dir(base_config["result_dir"])

    processor = SoftSensorDataProcessor(
        seq_len=base_config["seq_len"],
        train_ratio=base_config["train_ratio"],
        val_ratio=base_config["val_ratio"],
        batch_size=base_config["batch_size"],
        random_seed=base_config["seed"],
    )

    train_loader, val_loader, test_loader, scaler_y, info = processor.get_loaders(
        base_config["data_path"],
        base_config["dataset_name"]
    )

    # 结构消融：固定同一个 temporal backbone，比较结构模块贡献
    experiments = [
        ("samgcn_full", {
            "use_dynamic_graph": True,
            "use_hypergraph": True,
            "use_spatial": True,
            "model_type": "transformer",
        }),
        ("w_o_dynamic_graph", {
            "use_dynamic_graph": False,
            "use_hypergraph": True,
            "use_spatial": True,
            "model_type": "transformer",
        }),
        ("w_o_hypergraph", {
            "use_dynamic_graph": True,
            "use_hypergraph": False,
            "use_spatial": True,
            "model_type": "transformer",
        }),
        ("w_o_spatial", {
            "use_dynamic_graph": True,
            "use_hypergraph": True,
            "use_spatial": False,
            "model_type": "transformer",
        }),
        # 附加对比：同样结构下更换 temporal backbone，不作为严格结构消融，只作参考
        ("samgcn_lstm_backbone", {
            "use_dynamic_graph": True,
            "use_hypergraph": True,
            "use_spatial": True,
            "model_type": "lstm",
        }),
    ]

    results = []
    for exp_name, switches in experiments:
        exp_result = run_single_experiment(
            base_config=base_config,
            exp_name=exp_name,
            switches=switches,
            train_loader=train_loader,
            val_loader=val_loader,
            test_loader=test_loader,
            scaler_y=scaler_y,
            info=info,
        )
        results.append(exp_result)

    save_json(results, os.path.join(base_config["result_dir"], "ablation_results.json"))

    print("\n========== Ablation Summary ==========")
    for item in results:
        print(
            f"{item['experiment']:<24} | "
            f"Backbone: {item['model_type']:<11} | "
            f"RMSE: {item['rmse']:.6f} | "
            f"MAE: {item['mae']:.6f} | "
            f"R2: {item['r2']:.6f}"
        )


if __name__ == "__main__":
    main()
