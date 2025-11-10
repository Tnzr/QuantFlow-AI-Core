#!/usr/bin/env python3
"""
Training Script for QuantFlow-AI-Core

Trains models with forecasting backtrading loss.
"""

import torch
from src.dataloader import get_dataloader
from src.models import TemporalCNN

def train_model(csv_path: str, epochs: int = 10):
    dataloader = get_dataloader(csv_path)
    model = TemporalCNN(input_size=10, hidden_size=64, output_size=1)  # Adjust sizes
    optimizer = torch.optim.Adam(model.parameters())
    criterion = torch.nn.MSELoss()  # Placeholder; use backtrading loss

    for epoch in range(epochs):
        for batch in dataloader:
            inputs, targets = batch
            outputs = model(inputs)
            loss = criterion(outputs, targets)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        print(f"Epoch {epoch+1}, Loss: {loss.item()}")

if __name__ == "__main__":
    train_model("data/ticker_snapshots.csv")