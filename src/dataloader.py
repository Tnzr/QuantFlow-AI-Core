"""
Time Series DataLoader for QuantFlow-AI-Core

Handles sampling for financial forecasting with support for:
- Multiple tickers
- Time series sequences
- Live inference (sliding windows)
- Efficient Parquet loading
"""

import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
import numpy as np
from pathlib import Path
from typing import List, Tuple, Optional

class FinancialTimeSeriesDataset(Dataset):
    """
    Dataset for financial time series forecasting.

    Supports:
    - Multi-ticker data
    - Sliding window sequences
    - Multiple prediction horizons
    - Live inference mode
    """

    def __init__(
        self,
        data_path: str,
        tickers: List[str] = None,
        window_size: int = 60,  # 60 periods (e.g., 15min bars)
        forecast_horizons: List[int] = [1, 5, 15],  # Predict 1, 5, 15 steps ahead
        stride: int = 1,
        live_mode: bool = False,
        feature_cols: Optional[List[str]] = None,
        target_col: str = 'Close'
    ):
        """
        Args:
            data_path: Path to data directory or combined parquet file
            tickers: List of tickers to include (if None, uses all)
            window_size: Number of time steps in input sequence
            forecast_horizons: Steps ahead to predict
            stride: Step size for sliding window
            live_mode: If True, keeps most recent data for live inference
            feature_cols: Columns to use as features (if None, auto-detect)
            target_col: Column to predict
        """
        self.data_path = Path(data_path)
        self.tickers = tickers
        self.window_size = window_size
        self.forecast_horizons = forecast_horizons
        self.stride = stride
        self.live_mode = live_mode
        self.target_col = target_col

        # Load data
        self.data = self._load_data()

        # Filter tickers if specified
        if self.tickers:
            self.data = self.data[self.data['ticker'].isin(self.tickers)]

        # Auto-detect feature columns if not specified
        if feature_cols is None:
            exclude_cols = ['ticker', 'Dividends', 'Stock Splits']
            self.feature_cols = [col for col in self.data.columns
                               if col not in exclude_cols and col != target_col]
        else:
            self.feature_cols = feature_cols

        # Sort by ticker and time
        self.data = self.data.sort_values(['ticker', self.data.index.name or 'Date'])

        # Group by ticker for sequence generation
        self.ticker_groups = self.data.groupby('ticker')

        # Pre-compute valid indices for each ticker
        self.valid_indices = self._compute_valid_indices()

        print(f"Loaded {len(self.data)} total samples from {len(self.ticker_groups)} tickers")
        print(f"Feature columns: {len(self.feature_cols)}")
        print(f"Forecast horizons: {self.forecast_horizons}")

    def _load_data(self) -> pd.DataFrame:
        """Load data from Parquet file(s)."""
        if self.data_path.is_file() and self.data_path.suffix == '.parquet':
            return pd.read_parquet(self.data_path)
        elif self.data_path.is_dir():
            # Look for combined_history.parquet
            combined_file = self.data_path / 'combined_history.parquet'
            if combined_file.exists():
                return pd.read_parquet(combined_file)
            else:
                raise FileNotFoundError(f"No combined_history.parquet found in {self.data_path}")
        else:
            raise ValueError(f"Invalid data path: {self.data_path}")

    def _compute_valid_indices(self) -> List[Tuple[str, int]]:
        """Compute valid starting indices for sequences."""
        valid_indices = []
        for ticker, group in self.ticker_groups:
            group = group.reset_index(drop=True)
            max_start_idx = len(group) - self.window_size - max(self.forecast_horizons)
            if max_start_idx > 0:
                indices = list(range(0, max_start_idx + 1, self.stride))
                valid_indices.extend([(ticker, idx) for idx in indices])

        if self.live_mode and valid_indices:
            # For live mode, only keep most recent sequences
            valid_indices = sorted(valid_indices, key=lambda x: x[1], reverse=True)[:100]  # Last 100 sequences

        return valid_indices

    def __len__(self):
        return len(self.valid_indices)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Returns:
            input_sequence: (window_size, num_features)
            targets: (num_horizons,) - target values for each horizon
            mask: (num_horizons,) - boolean mask indicating valid targets
        """
        ticker, start_idx = self.valid_indices[idx]
        group = self.ticker_groups.get_group(ticker).reset_index(drop=True)

        # Extract input sequence
        sequence_data = group.iloc[start_idx:start_idx + self.window_size]
        features = sequence_data[self.feature_cols].values.astype(np.float32)

        # Extract targets for each horizon
        targets = []
        mask = []
        for horizon in self.forecast_horizons:
            target_idx = start_idx + self.window_size + horizon - 1
            if target_idx < len(group):
                target_value = group.iloc[target_idx][self.target_col]
                targets.append(target_value)
                mask.append(1.0)
            else:
                targets.append(0.0)  # Padding
                mask.append(0.0)

        return (
            torch.tensor(features, dtype=torch.float32),
            torch.tensor(targets, dtype=torch.float32),
            torch.tensor(mask, dtype=torch.float32)
        )

def get_dataloaders(
    data_path: str,
    batch_size: int = 32,
    train_split: float = 0.7,
    val_split: float = 0.2,
    **dataset_kwargs
):
    """
    Create train/val/test dataloaders with temporal split.
    """
    # Create full dataset
    full_dataset = FinancialTimeSeriesDataset(data_path, **dataset_kwargs)

    # Temporal split (not random, to preserve time order)
    total_samples = len(full_dataset)
    train_end = int(total_samples * train_split)
    val_end = int(total_samples * (train_split + val_split))

    train_dataset = torch.utils.data.Subset(full_dataset, range(0, train_end))
    val_dataset = torch.utils.data.Subset(full_dataset, range(train_end, val_end))
    test_dataset = torch.utils.data.Subset(full_dataset, range(val_end, total_samples))

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

    return train_loader, val_loader, test_loader

# Live inference helper
def create_live_inference_dataset(data_path: str, **kwargs):
    """Create dataset optimized for live inference."""
    kwargs['live_mode'] = True
    return FinancialTimeSeriesDataset(data_path, **kwargs)
