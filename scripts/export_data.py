#!/usr/bin/env python3
"""
Data Export Script for QuantFlow-AI-Core

Exports data from QuantFlow SQLite DB to CSV for ML training.
Includes OHLCV, fundamentals, indicators, and computed features.
"""

import sqlite3
import pandas as pd
import yfinance as yf
from pathlib import Path
import argparse

def export_quantflow_data(db_path: str, output_dir: str):
    """
    Export QuantFlow DB data to CSV files.

    Args:
        db_path: Path to QuantFlow SQLite DB.
        output_dir: Directory to save CSV files.
    """
    conn = sqlite3.connect(db_path)
    output_path = Path(output_dir)
    output_path.mkdir(exist_ok=True)

    # Export ticker_snapshots
    df_snapshots = pd.read_sql("SELECT * FROM ticker_snapshots", conn)
    df_snapshots.to_csv(output_path / "ticker_snapshots.csv", index=False)

    # Export yfinance data (assuming stored in tables)
    # Note: Adapt based on actual QuantFlow schema
    try:
        df_yfinance = pd.read_sql("SELECT * FROM yfinance_data", conn)
        df_yfinance.to_csv(output_path / "yfinance_data.csv", index=False)
    except:
        print("yfinance_data table not found; skipping.")

    # Fetch additional yfinance data for feature engineering
    tickers = df_snapshots['ticker'].unique()
    for ticker in tickers[:10]:  # Limit for demo; remove in production
        try:
            data = yf.Ticker(ticker)
            hist = data.history(period="max")
            info = data.info
            # Compute indicators here or save raw
            hist.to_csv(output_path / f"{ticker}_history.csv")
        except Exception as e:
            print(f"Error fetching {ticker}: {e}")

    print(f"Data exported to {output_dir}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Export QuantFlow data to CSV")
    parser.add_argument("--db", default="quantflow.db", help="Path to QuantFlow DB")
    parser.add_argument("--output", default="data", help="Output directory")
    args = parser.parse_args()
    export_quantflow_data(args.db, args.output)