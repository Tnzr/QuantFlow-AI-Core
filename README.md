# QuantFlow-AI-Core

A modular ML training repository for financial forecasting, signal generation, and portfolio management. Designed to integrate with [QuantFlow](https://github.com/Tnzr/QuantFlow) for seamless data acquisition and screening.

## Overview

QuantFlow-AI-Core provides advanced AI models for:
- Stock price forecasting across multiple time scales (intraday to monthly).
- Signal generation for trading entries/exits.
- Seasonality analysis and sentiment integration.
- Multi-asset portfolio optimization.
- LLM-enhanced reasoning with RAG and Reinforcement Learning.

Built on yfinance data and QuantFlow's screening capabilities, this repo enables predictive asset recommendation and dynamic allocation.

## Features

- **Multi-Scale Forecasting**: Intraday, daily, weekly, monthly patterns.
- **Comprehensive Indicators**: Technical, fundamental, and sentiment metrics.
- **Models**: TemporalCNN, Neural Processes, with/without Attention.
- **Seasonality**: Day-of-year and day-of-week patterns.
- **Sentiment**: FinBERT and LLM integration.
- **Reinforcement Learning**: Live trading policy learning.
- **Visualization**: Forward pass analysis and backtrading simulations.

## Quick Start

### Prerequisites
- Python 3.11+
- CUDA-compatible GPU (recommended)
- QuantFlow (for data integration)

### Setup
1. Clone the repo:
   ```bash
   git clone https://github.com/Tnzr/QuantFlow-AI-Core.git
   cd QuantFlow-AI-Core
   ```

2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

3. (Optional) If using as submodule in QuantFlow:
   ```bash
   cd QuantFlow
   git submodule update --init --recursive
   ```

## Usage

### Data Pipeline
The data pipeline supports both standalone yfinance fetching and QuantFlow DB integration.

#### Standalone Mode (Default)
Fetch data directly from yfinance with comprehensive features:
```bash
python scripts/export_data.py --config config.yaml --output data
```

Data will be saved in interval-specific subdirectories (e.g., `data/data_15min/` for 15m intervals).

#### Current Dataset
- **13 Major Stocks**: AAPL, GOOGL, AMZN, NVDA, NFLX, UNH, JPM, V, XOM, DUK, WMT, CAT, SPY
- **15-minute intervals** over 60 days (~1,541 bars per ticker)
- **19 Features** per timestep: OHLCV + 14 technical indicators + seasonality
- **Storage**: Compressed Parquet format for efficient ML training

#### QuantFlow Integration
If QuantFlow DB is available, export existing data:
- Set `quantflow_integration.use_quantflow_db: true` in `config.yaml`
- Run the same command; it will fall back to DB export if yfinance fails

#### Configuration
Edit `config.yaml` to customize:
- Universe of tickers
- Data period and interval
- Features to include (fundamentals, options, news, holders)
- Indicator and seasonality computation

### Training Pipeline

#### DataLoader
```python
from src.dataloader import get_dataloaders

# Load data with time series sequences
train_loader, val_loader, test_loader = get_dataloaders(
    data_path='data/data_15min/combined_history.parquet',
    window_size=60,  # 60 time steps input
    forecast_horizons=[1, 5, 15],  # Predict 1, 5, 15 steps ahead
    batch_size=32
)
```

#### Model Training
- Use the Dataloader for sampling.
- Train models with forecasting backtrading loss.
- Visualize results with the dashboard.

### Advanced Features
- Integrate sentiment with FinBERT.
- Add LLM reasoning via MCP.
- Train RL agents for live trading.

## Project Status

### ✅ Completed
- **Data Pipeline**: Complete yfinance integration with Parquet storage
- **PyTorch Stack**: CUDA 12.1 support, ONNX, transformers, experiment tracking
- **DataLoader**: Multi-ticker time series support with sliding windows
- **Infrastructure**: Git submodule setup, comprehensive requirements

### 🚧 In Progress
- **Baseline Models**: TemporalCNN, LSTM implementations
- **Training Pipeline**: MLflow/W&B integration, hyperparameter tuning
- **Evaluation**: Backtesting framework, risk metrics

### 📋 Next Steps
- Implement core ML models and training loops
- Set up experiment tracking and model registry
- Develop live inference capabilities
- Add sentiment analysis and LLM integration

## Development Plan

See [docs/DEVELOPMENT_PLAN.md](docs/DEVELOPMENT_PLAN.md) for detailed roadmap and phases.

## Contributing

1. Fork the repo.
2. Create a feature branch.
3. Submit a PR with tests.

## License

MIT License. See LICENSE for details.