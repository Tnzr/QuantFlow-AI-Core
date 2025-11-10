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

## Installation

### Prerequisites
- Python 3.8+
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

### Data Integration
- Export data from QuantFlow DB to CSV using the provided scripts.
- Run feature engineering for indicators and seasonality.

### Training
- Use the Dataloader for sampling.
- Train models with forecasting backtrading loss.
- Visualize results with the dashboard.

### Advanced Features
- Integrate sentiment with FinBERT.
- Add LLM reasoning via MCP.
- Train RL agents for live trading.

## Development Plan

See [docs/DEVELOPMENT_PLAN.md](docs/DEVELOPMENT_PLAN.md) for detailed roadmap and phases.

## Contributing

1. Fork the repo.
2. Create a feature branch.
3. Submit a PR with tests.

## License

MIT License. See LICENSE for details.