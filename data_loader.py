import os

import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, Dataset


class SequenceDataset(Dataset):
    def __init__(self, x, y):
        self.x = torch.tensor(x, dtype=torch.float32)
        self.y = torch.tensor(y, dtype=torch.float32)

    def __len__(self):
        return len(self.x)

    def __getitem__(self, idx):
        return self.x[idx], self.y[idx]


class SoftSensorDataProcessor:
    """
    Supported datasets:
    1. Debutanizer: u1...u7 -> y
    2. SRU:         u1...u5 -> y1, y2
    """

    def __init__(
        self,
        seq_len=20,
        train_ratio=0.7,
        val_ratio=0.15,
        batch_size=64,
        random_seed=42,
        scale_data=True,
    ):
        self.seq_len = seq_len
        self.train_ratio = train_ratio
        self.val_ratio = val_ratio
        self.batch_size = batch_size
        self.random_seed = random_seed
        self.scale_data = scale_data

        self.scaler_x = StandardScaler()
        self.scaler_y = StandardScaler()

        self.feature_cols = None
        self.target_cols = None
        self.dataset_name = None

    def _get_dataset_schema(self, dataset_name):
        dataset_name = dataset_name.lower()
        if dataset_name == "debutanizer":
            feature_cols = ["u1", "u2", "u3", "u4", "u5", "u6", "u7"]
            target_cols = ["y"]
        elif dataset_name == "sru":
            feature_cols = ["u1", "u2", "u3", "u4", "u5"]
            target_cols = ["y1", "y2"]
        else:
            raise ValueError("dataset_name must be either 'debutanizer' or 'sru'")
        return feature_cols, target_cols

    def _read_table(self, file_path, dataset_name):
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"Data file not found: {file_path}")

        self.dataset_name = dataset_name.lower()
        self.feature_cols, self.target_cols = self._get_dataset_schema(self.dataset_name)
        expected_cols = self.feature_cols + self.target_cols
        ext = os.path.splitext(file_path)[1].lower()

        try:
            if ext == ".csv":
                df = pd.read_csv(file_path)
            else:
                df = self._read_text_table(file_path, expected_cols)
        except Exception as exc:
            raise ValueError(f"Failed to read data file '{file_path}': {exc}") from exc

        df.columns = [str(col).strip() for col in df.columns]

        if list(df.columns) != expected_cols and df.shape[1] == len(expected_cols):
            if not all(col in df.columns for col in expected_cols):
                df.columns = expected_cols

        missing_cols = [col for col in expected_cols if col not in df.columns]
        if missing_cols:
            raise ValueError(
                f"Missing required columns for {self.dataset_name}: {missing_cols}. "
                f"Current columns: {list(df.columns)}"
            )

        df = df[expected_cols].copy()
        for col in expected_cols:
            df[col] = pd.to_numeric(df[col], errors="coerce")

        df = df.replace([np.inf, -np.inf], np.nan).dropna().reset_index(drop=True)

        if len(df) <= self.seq_len:
            raise ValueError(
                f"The dataset is too short for seq_len={self.seq_len}. "
                f"Available rows after cleaning: {len(df)}"
            )

        print(f"\n=== Loaded {dataset_name} ===")
        print(f"Data shape: {df.shape}")
        print(f"Feature cols: {self.feature_cols}")
        print(f"Target cols: {self.target_cols}")

        return df, ext or "text"

    def _read_text_table(self, file_path, expected_cols):
        with open(file_path, "r", encoding="utf-8", errors="ignore") as file:
            lines = file.readlines()

        non_empty_lines = [line.strip() for line in lines if line.strip()]
        first_non_empty_line = non_empty_lines[0] if non_empty_lines else ""

        if self.dataset_name == "sru" and "SRU" in first_non_empty_line:
            data_start = 0
            for idx, line in enumerate(lines):
                stripped = line.strip()
                if not stripped:
                    continue
                tokens = stripped.split()
                if len(tokens) == len(expected_cols):
                    data_start = idx
                    break
            return pd.read_csv(
                file_path,
                sep=r"\s+",
                engine="python",
                skiprows=data_start,
                header=None,
                names=expected_cols,
            )

        return pd.read_csv(file_path, sep=r"\s+", engine="python")

    def _build_sequences(self, x, y):
        seq_x, seq_y = [], []
        total_len = len(x)

        for i in range(total_len - self.seq_len):
            seq_x.append(x[i : i + self.seq_len])
            seq_y.append(y[i + self.seq_len])

        return np.asarray(seq_x, dtype=np.float32), np.asarray(seq_y, dtype=np.float32)

    def _split_data(self, df):
        n = len(df)
        train_end = int(n * self.train_ratio)
        val_end = int(n * (self.train_ratio + self.val_ratio))

        train_df = df.iloc[:train_end].copy()
        val_df = df.iloc[train_end:val_end].copy()
        test_df = df.iloc[val_end:].copy()

        return train_df, val_df, test_df

    def _validate_splits(self, train_df, val_df, test_df):
        split_sizes = {
            "train": len(train_df),
            "val": len(val_df),
            "test": len(test_df),
        }

        if split_sizes["train"] <= self.seq_len:
            raise ValueError(
                f"Training split is too short for seq_len={self.seq_len}. "
                f"Training rows: {split_sizes['train']}"
            )
        if split_sizes["val"] <= self.seq_len:
            raise ValueError(
                f"Validation split is too short for seq_len={self.seq_len}. "
                f"Validation rows: {split_sizes['val']}. Reduce seq_len or adjust split ratios."
            )
        if split_sizes["test"] <= self.seq_len:
            raise ValueError(
                f"Test split is too short for seq_len={self.seq_len}. "
                f"Test rows: {split_sizes['test']}. Reduce seq_len or adjust split ratios."
            )

    def get_loaders(self, file_path, dataset_name):
        df, file_type = self._read_table(file_path, dataset_name)
        train_df, val_df, test_df = self._split_data(df)
        self._validate_splits(train_df, val_df, test_df)

        x_train = train_df[self.feature_cols].values
        y_train = train_df[self.target_cols].values
        x_val = val_df[self.feature_cols].values
        y_val = val_df[self.target_cols].values
        x_test = test_df[self.feature_cols].values
        y_test = test_df[self.target_cols].values

        if self.scale_data:
            x_train = self.scaler_x.fit_transform(x_train)
            y_train = self.scaler_y.fit_transform(y_train)
            x_val = self.scaler_x.transform(x_val)
            y_val = self.scaler_y.transform(y_val)
            x_test = self.scaler_x.transform(x_test)
            y_test = self.scaler_y.transform(y_test)
        else:
            self.scaler_x = None
            self.scaler_y = None

        train_seq_x, train_seq_y = self._build_sequences(x_train, y_train)
        val_seq_x, val_seq_y = self._build_sequences(x_val, y_val)
        test_seq_x, test_seq_y = self._build_sequences(x_test, y_test)

        generator = torch.Generator()
        generator.manual_seed(self.random_seed)

        train_loader = DataLoader(
            SequenceDataset(train_seq_x, train_seq_y),
            batch_size=self.batch_size,
            shuffle=True,
            generator=generator,
        )
        val_loader = DataLoader(
            SequenceDataset(val_seq_x, val_seq_y),
            batch_size=self.batch_size,
            shuffle=False,
        )
        test_loader = DataLoader(
            SequenceDataset(test_seq_x, test_seq_y),
            batch_size=self.batch_size,
            shuffle=False,
        )

        info = {
            "dataset_name": dataset_name,
            "file_path": os.path.abspath(file_path),
            "file_type": file_type,
            "feature_cols": self.feature_cols,
            "target_cols": self.target_cols,
            "num_features": len(self.feature_cols),
            "num_targets": len(self.target_cols),
            "raw_train_rows": len(train_df),
            "raw_val_rows": len(val_df),
            "raw_test_rows": len(test_df),
            "train_size": len(train_seq_x),
            "val_size": len(val_seq_x),
            "test_size": len(test_seq_x),
            "scale_data": self.scale_data,
        }

        return train_loader, val_loader, test_loader, self.scaler_y, info
