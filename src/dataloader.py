"""
Dataloader for QuantFlow-AI-Core

Handles intricate sampling for forecasting tasks.
"""

import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader

class FinancialDataset(Dataset):
    def __init__(self, csv_path: str, window_size: int = 30, forecast_horizon: int = 1):
        self.data = pd.read_csv(csv_path)
        self.window_size = window_size
        self.forecast_horizon = forecast_horizon
        # Preprocess: Add features, seasonality, etc.

    def __len__(self):
        return len(self.data) - self.window_size - self.forecast_horizon

    def __getitem__(self, idx):
        window = self.data.iloc[idx:idx+self.window_size]
        target = self.data.iloc[idx+self.window_size+self.forecast_horizon]['close']  # Example
        # Convert to tensors
        return torch.tensor(window.values, dtype=torch.float32), torch.tensor(target, dtype=torch.float32)

def get_dataloader(csv_path: str, batch_size: int = 32):
    dataset = FinancialDataset(csv_path)
    return DataLoader(dataset, batch_size=batch_size, shuffle=True)