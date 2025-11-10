# QuantFlow-AI-Core Development Plan Spec Sheet

## Overview
QuantFlow-AI-Core is a modular ML training repository designed to integrate with QuantFlow's existing Finviz screening and yfinance data acquisition capabilities. This spec outlines a comprehensive development roadmap from Proof of Concept (PoC) to advanced Multi-Asset Management with Reinforcement Learning (RL), focusing on forecasting, signal generation, seasonality, sentiment analysis, and LLM reasoning. The system leverages multi-scale patterns (intraday, daily, weekly, monthly) and all available yfinance metrics/indicators for robust financial modeling.

## Key Objectives
- **Modularity**: Standalone repo that can be used independently or as a submodule in QuantFlow.
- **Integration**: Seamless data export from QuantFlow's SQLite DB to CSV for training.
- **Scalability**: Support for multi-asset portfolios, dynamic stop-loss, and live data integration.
- **Evaluation**: Forecasting backtrading as loss function, with visualization for model analysis.
- **Models**: Baseline TemporalCNN and Neural Processes, with/without Attention mechanisms.
- **Phases**: Incremental development from PoC to RL-assisted trading.

## Current Status (November 2025)

### ✅ **Completed - Phase 1 Foundation**
- **Data Pipeline**: Complete yfinance integration with Parquet storage, interval-specific directories
- **PyTorch Stack**: CUDA 12.1 support, ONNX, transformers, experiment tracking (W&B, Optuna)
- **DataLoader**: Multi-ticker time series support with sliding windows, multi-horizon forecasting
- **Infrastructure**: Git submodule setup, comprehensive requirements, project structure
- **Dataset**: 13 major stocks, 15m intervals, 60 days, 19 features per timestep

### 🚧 **In Progress - Phase 1 Completion**
- **Baseline Models**: TemporalCNN, LSTM implementations
- **Training Pipeline**: MLflow/W&B integration, hyperparameter tuning
- **Evaluation**: Backtesting framework, risk metrics

---

## Phase 1: Proof of Concept (PoC) - Forecasting and Signal Generation
### Objectives
- Establish baseline forecasting for stock price movements using historical data.
- Define signal generation for entry/exit points.
- Integrate with QuantFlow for data export and basic visualization.

### Technical Components
- **Data Acquisition**: ✅ **COMPLETED**
  - Export QuantFlow DB (ticker_snapshots, yfinance data) to CSV format.
  - Include OHLCV, volume, dividends, splits, fundamentals (P/E, Beta, etc.), financial statements, holders, analyst recommendations, options data.
  - Compute indicators: SMA, EMA, MACD, RSI, Stochastic, Bollinger Bands, ATR, Pivot Points, Valuation Ratios (P/E, P/S, P/B), Profitability (ROE, ROA), Financial Health (Debt-to-Equity), Sentiment (Put/Call ratios).
  - Multi-scale: Aggregate intraday (if available), daily, weekly, monthly data.

- **Feature Engineering**: ✅ **COMPLETED**
  - Time-series features: Lagged prices, returns, volatility measures.
  - Categorical features: Sector, industry from QuantFlow DB.
  - Normalization: Z-score or Min-Max scaling for numerical features.

- **Dataloader**: ✅ **COMPLETED**
  - Intricate sampling: Sliding windows for forecasting horizons (e.g., 1-day, 1-week, 1-month ahead).
  - Batch sampling: Random or sequential for training stability.
  - Handle missing data: Imputation or masking for incomplete series.

- **Signal Generator**: 🚧 **IN PROGRESS**
  - Define entry signals: Based on technical indicators (e.g., RSI crossover, MACD divergence).
  - Exit signals: Profit targets, stop-loss levels.
  - Label generation: Binary/multi-class for buy/hold/sell, or regression for price targets.

- **Model Architecture**: 🚧 **IN PROGRESS**
  - **TemporalCNN**: Convolutional layers for temporal patterns, followed by dense layers for forecasting.
  - **Neural Processes**: Probabilistic forecasting with global and local representations.
  - Baseline: No Attention; focus on convolutional/recurrent structures.
  - Output: Price forecasts or signal probabilities.

- **Training**: 🚧 **IN PROGRESS**
  - Loss Function: Forecasting backtrading (e.g., Sharpe ratio, cumulative returns as proxy).
  - Optimizer: Adam with learning rate scheduling.
  - Validation: Time-series split (train on past, validate on future).

- **Evaluation & Visualization**: 🚧 **IN PROGRESS**
  - Forward Pass: Simulate predictions on holdout data with charts (predicted vs. actual prices).
  - Metrics: MAE, RMSE for forecasts; Precision/Recall for signals.
  - Visualization: Plot misses (e.g., where model under/overestimates), cumulative P&L.

### Deliverables
- ✅ Data export script from QuantFlow DB to CSV.
- ✅ Basic Dataloader class.
- 🚧 Signal generator module.
- 🚧 Baseline TemporalCNN and Neural Processes models.
- 🚧 Training script with backtrading loss.
- 🚧 Visualization dashboard (Streamlit or Matplotlib).

## Phase 2: Seasonality Integration
### Objectives
- Incorporate seasonal patterns to improve forecasting accuracy.
- Precompute or learn seasonality as features.

### Technical Components
- **Seasonality Features**: ✅ **COMPLETED**
  - Day of Year (DOY): Group by Julian day for annual cycles (e.g., holiday effects).
  - Day of Week: Weekly patterns (e.g., Monday effect).
  - Methods: 
    - Input features: Cosine/sine encoding for DOY/DOW to reduce dimensionality.
    - Precomputed vectors: Average returns by DOY/DOW for sectors/stocks.
    - Learned: Allow model to discover patterns via embeddings.

- **Integration**: ✅ **COMPLETED**
  - Add to feature set in Dataloader.
  - Train models with seasonality as auxiliary input.

- **Evaluation**:
  - Compare performance with/without seasonality.
  - Visualize seasonal forecasts vs. actuals.

### Deliverables
- ✅ Seasonality feature engineering module.
- 🚧 Updated models to incorporate seasonality.
- 🚧 Comparative analysis report.

## Phase 3: Sentiment Analysis
### Objectives
- Add sentiment from news and analyst data for enhanced signals.
- Start with FinBERT, evolve to LLM integration.

### Technical Components
- **Data Sources**:
  - News: yfinance news feed or external APIs (e.g., Alpha Vantage).
  - Analyst: Recommendations from yfinance.
  - Preprocessing: Text cleaning, tokenization.

- **Sentiment Models**:
  - FinBERT: Fine-tune or use pre-trained for sentiment scores (positive/negative/neutral).
  - Aggregation: Daily/weekly sentiment averages.

- **Integration**:
  - Add sentiment scores to feature set.
  - Multi-modal input: Combine with technical/fundamental features.

- **Evaluation**:
  - Ablation study: Performance with/without sentiment.
  - Sentiment impact visualization.

### Deliverables
- Sentiment extraction pipeline.
- FinBERT integration.
- Updated Dataloader and models.

## Phase 4: Multi-Asset Management (Technical + Seasonality + Simple Sentiment)
### Objectives
- Extend to portfolio-level forecasting and allocation.
- Combine all features for holistic predictions.

### Technical Components
- **Multi-Asset Features**:
  - Correlations, betas across assets.
  - Portfolio-level indicators: Sharpe, Sortino ratios.

- **Model Extensions**:
  - Multi-head outputs: Forecasts for multiple assets.
  - Attention: Add self-attention for inter-asset dependencies.

- **Signal Generation**:
  - Portfolio rebalancing signals: Buy/sell weights.
  - Risk management: Dynamic stop-loss based on volatility.

- **Training**:
  - Loss: Portfolio backtesting (e.g., maximize returns with risk constraints).

### Deliverables
- Multi-asset Dataloader.
- Attention-enhanced models.
- Portfolio simulation and visualization.

## Phase 5: Advanced Features - RAG / MCP LLM Reasoning
### Objectives
- Integrate LLM for contextual reasoning and advanced sentiment.
- Use Retrieval-Augmented Generation (RAG) for knowledge integration.

### Technical Components
- **LLM Integration**:
  - Model Context Protocol (MCP) for structured queries.
  - RAG: Retrieve relevant financial knowledge (e.g., news, reports) for context.

- **Reasoning**:
  - Generate explanations for signals.
  - Dynamic feature weighting based on LLM insights.

- **Reinforcement Learning**:
  - RL Agent: Learn trading policies from live data.
  - Environment: Simulated or live QuantFlow integration.
  - Rewards: P&L, Sharpe ratio.

### Deliverables
- LLM pipeline with RAG.
- RL training framework.
- Live integration PoC.

## General Technical Considerations
- **Data Pipeline**: Robust export from QuantFlow DB, including error handling for missing data.
- **Scalability**: Use PyTorch/TensorFlow for GPU acceleration.
- **Versioning**: Model checkpoints, experiment tracking (e.g., MLflow).
- **Ethics/Security**: No sensitive data exposure; comply with regulations.
- **Testing**: Unit tests for components, integration tests with QuantFlow.

## Timeline and Milestones
- ✅ **Phase 1 Foundation**: Completed (Data pipeline, PyTorch setup, DataLoader)
- 🚧 **Phase 1 Completion**: 1-2 weeks (Models, training, evaluation)
- 🚧 **Phase 2**: 2-3 weeks (Seasonality integration)
- 🚧 **Phase 3**: 3-4 weeks (Sentiment analysis)
- 🚧 **Phase 4**: 4-5 weeks (Multi-asset management)
- 🚧 **Phase 5**: 6-8 weeks (LLM + RL)

This spec provides a blueprint for building QuantFlow-AI-Core, ensuring comprehensive coverage of financial ML tasks while maintaining integration with QuantFlow.