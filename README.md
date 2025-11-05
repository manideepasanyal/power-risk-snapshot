#  German Power Price Risk Snapshot (2024)

A short energy market risk analysis project that quantifies daily price volatility and Value-at-Risk (VaR) using SMARD.de day-ahead electricity prices for Germany/Luxembourg.

## function
- Loads hourly day-ahead prices (SMARD CSV)
- Aggregates to daily averages
- Computes daily returns, volatility, and 95% VaR
- Generates charts and a one-page Markdown summary

## libraries
Python • pandas • matplotlib • dateutil

## how to run
```bash
pip install pandas matplotlib python-dateutil
python risk_snapshot.py --csv data/your_file.csv --year 2024
