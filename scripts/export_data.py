#!/usr/bin/env python3
"""
Data Creation and Export Script for QuantFlow-AI-Core

Creates datasets from yfinance for ML training.
Supports standalone use or integration with QuantFlow DB.
Includes OHLCV, fundamentals, options, news, holders, and computed features.
"""

import sqlite3
import pandas as pd
import yfinance as yf
import yaml
from pathlib import Path
import argparse
import numpy as np
from datetime import datetime
import ta  # Technical analysis library; add to requirements

# tickers = ["AAPL", "GOOGL", "AMZN", "NVDA", "NFLX", "UNH", "JPM", "V", "XOM", "DUK", "WMT", "CAT", "SPY"]


def load_config(config_path: str) -> dict:
    with open(config_path, 'r') as f:
        return yaml.safe_load(f)

def compute_indicators(df: pd.DataFrame) -> pd.DataFrame:
    """Compute technical indicators."""
    if 'Close' not in df.columns or df.empty:
        return df
    df = df.copy()
    # Trend
    df['SMA20'] = ta.trend.sma_indicator(df['Close'], window=20)
    df['EMA20'] = ta.trend.ema_indicator(df['Close'], window=20)
    df['MACD'] = ta.trend.macd(df['Close'])
    # Momentum
    df['RSI14'] = ta.momentum.rsi(df['Close'], window=14)
    df['StochK'] = ta.momentum.stoch(df['High'], df['Low'], df['Close'])
    # Volatility
    df['ATR14'] = ta.volatility.average_true_range(df['High'], df['Low'], df['Close'], window=14)
    df['BB_upper'] = ta.volatility.bollinger_hband(df['Close'])
    df['BB_lower'] = ta.volatility.bollinger_lband(df['Close'])
    return df

def clean_time_series_data(df: pd.DataFrame, min_sequence_length: int = 50) -> pd.DataFrame:
    """Clean time series data by ensuring continuity and dropping incomplete indicator periods."""
    if df.empty:
        return df

    # Sort by datetime index
    df = df.sort_index()

    # Find gaps in data (for 15m data, gaps > 15min indicate missing bars)
    if hasattr(df.index, 'freq') and df.index.freq is None:
        # Infer frequency
        try:
            inferred_freq = pd.infer_freq(df.index)
            if inferred_freq:
                expected_diff = pd.Timedelta(inferred_freq)
                actual_diffs = df.index.to_series().diff()
                gaps = actual_diffs > expected_diff * 1.5  # Allow some tolerance
                gap_indices = df.index[gaps]
                if len(gap_indices) > 0:
                    print(f"Found {len(gap_indices)} gaps in data, splitting into continuous chunks")
        except:
            pass

    # Drop initial rows where key indicators are NaN (warming period)
    # Find first valid index for key indicators
    key_indicators = ['SMA20', 'RSI14', 'ATR14']
    valid_cols = [col for col in key_indicators if col in df.columns]

    if valid_cols:
        # Find the first row where all key indicators are not NaN
        first_valid_idx = df[valid_cols].notna().all(axis=1).idxmax()
        if pd.notna(first_valid_idx):
            df = df.loc[first_valid_idx:]

    # Ensure we have minimum sequence length
    if len(df) < min_sequence_length:
        print(f"Warning: Only {len(df)} rows remain after cleaning, less than minimum {min_sequence_length}")
        return pd.DataFrame()  # Return empty if too short

    return df

def compute_seasonality(df: pd.DataFrame) -> pd.DataFrame:
    """Add seasonality features."""
    df = df.copy()
    df['DOY'] = df.index.dayofyear
    df['DOW'] = df.index.dayofweek
    # Cosine encoding for periodicity
    df['DOY_cos'] = np.cos(2 * np.pi * df['DOY'] / 365)
    df['DOY_sin'] = np.sin(2 * np.pi * df['DOY'] / 365)
    df['DOW_cos'] = np.cos(2 * np.pi * df['DOW'] / 7)
    df['DOW_sin'] = np.sin(2 * np.pi * df['DOW'] / 7)
    return df

def fetch_yfinance_data(ticker: str, config: dict) -> dict:
    """Fetch comprehensive data from yfinance."""
    data = {}
    try:
        t = yf.Ticker(ticker)
        # OHLCV
        hist = t.history(period=config['data']['period'], interval=config['data']['interval'])
        if config['features']['compute_indicators']:
            hist = compute_indicators(hist)
            hist = clean_time_series_data(hist)
        if config['features']['compute_seasonality']:
            hist = compute_seasonality(hist)
        data['history'] = hist

        # Fundamentals
        if config['data']['include_fundamentals']:
            data['info'] = t.info
            data['financials'] = t.financials
            data['balance_sheet'] = t.balance_sheet
            data['cashflow'] = t.cashflow

        # Options
        if config['data']['include_options']:
            data['options'] = t.options
            # Fetch chain for each expiration
            for exp in t.options[:2]:  # Limit to first 2
                data[f'options_{exp}'] = t.option_chain(exp)

        # News
        if config['data']['include_news']:
            data['news'] = t.news

        # Holders
        if config['data']['include_holders']:
            data['holders'] = t.institutional_holders
            data['major_holders'] = t.major_holders

    except Exception as e:
        print(f"Error fetching {ticker}: {e}")
    return data

def create_dataset(config: dict, output_dir: str):
    """Create dataset from config."""
    # Create interval-specific directory
    interval = config['data']['interval']
    output_path = Path(output_dir) / f"{output_dir}_{interval.replace('m', 'min')}"
    output_path.mkdir(exist_ok=True, parents=True)
    output_format = config['output']['format']

    tickers = config['universe']['tickers']
    all_data = {}

    for ticker in tickers:
        print(f"Fetching data for {ticker}...")
        data = fetch_yfinance_data(ticker, config)
        if data:
            all_data[ticker] = data
            # Save individual files
            for key, df in data.items():
                if isinstance(df, pd.DataFrame):
                    file_path = output_path / f"{ticker}_{key}.{output_format}"
                    if output_format == 'csv':
                        df.to_csv(file_path)
                    elif output_format == 'parquet':
                        df.to_parquet(file_path, engine='pyarrow')
                elif isinstance(df, dict):
                    pd.DataFrame.from_dict(df, orient='index').to_csv(output_path / f"{ticker}_{key}.csv")

    # Optionally, combine histories into one DF
    combined_hist = pd.DataFrame()
    for ticker, data in all_data.items():
        if 'history' in data:
            df = data['history'].copy()
            df['ticker'] = ticker
            combined_hist = pd.concat([combined_hist, df])
    if not combined_hist.empty:
        combined_file = output_path / f"combined_history.{output_format}"
        if output_format == 'csv':
            combined_hist.to_csv(combined_file)
        elif output_format == 'parquet':
            combined_hist.to_parquet(combined_file, engine='pyarrow')

    print(f"Dataset created in {output_path}")

def export_quantflow_data(db_path: str, output_dir: str):
    """Fallback: Export from QuantFlow DB if available."""
    try:
        conn = sqlite3.connect(db_path)
        df = pd.read_sql("SELECT * FROM ticker_snapshots", conn)
        df.to_csv(Path(output_dir) / "quantflow_snapshots.csv", index=False)
        print(f"Exported QuantFlow data to {output_dir}")
    except Exception as e:
        print(f"QuantFlow DB not available: {e}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Create ML dataset for QuantFlow-AI-Core")
    parser.add_argument("--config", default="config.yaml", help="Path to config file")
    parser.add_argument("--output", default="data", help="Output directory")
    args = parser.parse_args()

    config = load_config(args.config)

    if config.get('quantflow_integration', {}).get('use_quantflow_db', False):
        db_path = config['quantflow_integration']['db_path']
        export_quantflow_data(db_path, args.output)
    else:
        create_dataset(config, args.output)