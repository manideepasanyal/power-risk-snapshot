# -*- coding: utf-8 -*-
"""
German Power Price Risk Snapshot (SMARD Day-Ahead)
- Reads hourly day-ahead prices from SMARD.de (DE/LU)
- Aggregates to daily average
- Computes daily returns, volatility, VaR (parametric & historical)
- Exports charts and a one-page markdown summary

Run:
  pip install pandas matplotlib python-dateutil
  python risk_snapshot.py --csv data/your_file.csv --year 2024

Author: <your name>
"""

import argparse
from pathlib import Path
import pandas as pd
import numpy as np
from dateutil import parser as dtparser
import matplotlib.pyplot as plt

plt.rcParams["figure.dpi"] = 140

# ---------- Robust CSV loader for SMARD formats ----------
def load_smard_prices(csv_path: Path) -> pd.DataFrame:
    """
    Parses SMARD CSVs in multiple layouts, including:
    - Comparison/aggregate export with columns: 'Start date','End date','Germany/Luxembourg [€/MWh] ...'
    - Simple EN/DE layouts with Date/Time or a single timestamp column
    Returns columns: ['ts','price_eur_mwh'] (ts timezone-naive)
    """
    import pandas as pd
    from dateutil import parser as dtparser

    tried = []

    def _finish(df, ts_series, price_series):
        ts = pd.to_datetime(ts_series.apply(lambda x: dtparser.parse(str(x))), errors="coerce")
        price = pd.to_numeric(price_series, errors="coerce")
        out = pd.DataFrame({"ts": ts, "price_eur_mwh": price}).dropna().sort_values("ts").reset_index(drop=True)
        return out

    # Try ; separator, decimal comma
    for kwargs in ({"sep": ";", "decimal": ","}, {"sep": ",", "decimal": "."}, {}):
        try:
            df = pd.read_csv(csv_path, **kwargs)
            cols = [c.strip() for c in df.columns]
            df.columns = cols

            lower = {c.lower(): c for c in cols}

            # --- Pattern 1: "Start date" / "End date" + a DE/LU price column
            start_col = next((c for c in cols if c.lower().startswith("start date")), None)
            if start_col:
                # find a price column for Germany/Luxembourg in €/MWh
                price_cols = [c for c in cols if ("germany/luxembourg" in c.lower() or "de/lu" in c.lower()) and "€" in c]
                if not price_cols:
                    # fallback: any column with DE/LU and MWh
                    price_cols = [c for c in cols if ("germany" in c.lower() or "de/lu" in c.lower()) and "mwh" in c.lower()]
                if price_cols:
                    return _finish(df, df[start_col], df[price_cols[0]])

            # --- Pattern 2: Date + Time + a price column containing Auktion/Day-Ahead/Price
            date_col = next((c for c in cols if c.lower() in {"date", "datum"}), None)
            time_col = next((c for c in cols if c.lower() in {"time", "uhrzeit"}), None)
            price_col = next((c for c in cols if any(k in c.lower() for k in ["auktion", "auction", "day-ahead", "price", "preis"])), None)
            if date_col and time_col and price_col:
                ts_series = df[date_col].astype(str) + " " + df[time_col].astype(str)
                return _finish(df, ts_series, df[price_col])

            # --- Pattern 3: Single timestamp column + price
            ts_col = next((c for c in cols if any(k in c.lower() for k in ["timestamp", "utc time", "zeit", "datum und uhrzeit", "datetime"])), None)
            if ts_col and price_col:
                return _finish(df, df[ts_col], df[price_col])

            tried.append((f"read_csv{kwargs}", cols))
        except Exception as e:
            tried.append((f"read_csv{kwargs} error", str(e)))

    raise ValueError(f"Could not parse CSV. Tried patterns: {tried}")


# ---------- Risk calculations ----------
def compute_daily_series(df_hourly: pd.DataFrame, year: int | None = None) -> pd.DataFrame:
    s = df_hourly.copy()
    if year:
        s = s[(s["ts"].dt.year == year)]
    s = s.set_index("ts").sort_index()
    daily = s["price_eur_mwh"].resample("D").mean().dropna()
    return daily.to_frame(name="price_eur_mwh")

def compute_metrics(daily_df: pd.DataFrame) -> dict:
    df = daily_df.copy()
    df["ret"] = df["price_eur_mwh"].pct_change()
    df = df.dropna()
    mean_ret = df["ret"].mean()
    vol = df["ret"].std(ddof=0)  # population stdev (to match Excel STDEV.P)
    var95_param = mean_ret - 1.65 * vol                # parametric (normal)
    var95_hist = df["ret"].quantile(0.05, interpolation="linear")  # historical (5% quantile)
    avg_price = df["price_eur_mwh"].mean()
    return {
        "n_days": int(df.shape[0]),
        "avg_price": float(avg_price),
        "mean_ret": float(mean_ret),
        "vol": float(vol),
        "var95_param": float(var95_param),
        "var95_hist": float(var95_hist),
        "daily_df": df,
    }

# ---------- Plotting ----------
def plot_price_trend(daily_df: pd.DataFrame, outdir: Path, title_suffix="(DE/LU Day-Ahead)"):
    fig = plt.figure()
    ax = fig.gca()
    ax.plot(daily_df.index, daily_df["price_eur_mwh"])
    ax.set_title(f"German Day-Ahead Electricity Prices {title_suffix}")
    ax.set_xlabel("Date")
    ax.set_ylabel("€/MWh")
    fig.tight_layout()
    path = outdir / "chart_prices.png"
    fig.savefig(path)
    plt.close(fig)
    return path

def plot_return_hist(daily_df: pd.DataFrame, outdir: Path, bins=30):
    df = daily_df.dropna()
    fig = plt.figure()
    ax = fig.gca()
    ax.hist(df["ret"].values, bins=bins)
    ax.set_title("Distribution of Daily Returns")
    ax.set_xlabel("Daily return")
    ax.set_ylabel("Frequency")
    fig.tight_layout()
    path = outdir / "chart_returns_hist.png"
    fig.savefig(path)
    plt.close(fig)
    return path

# ---------- Summary export ----------
def write_summary(md_path: Path, year: int, m: dict, price_chart: Path, hist_chart: Path):
    def pct(x): return f"{x*100:.2f}%"
    content = f"""# Market Risk Snapshot – German Power Prices ({year})

**Source:** SMARD.de (DE/LU Day-Ahead Auction, hourly → daily averages)

**Key metrics (daily):**
- Observations: **{m['n_days']}**
- Average price: **€{m['avg_price']:.2f}/MWh**
- Mean return: **{pct(m['mean_ret'])}**
- Volatility (stdev): **{pct(m['vol'])}**
- 95% VaR (parametric/normal): **{pct(m['var95_param'])}**
- 95% VaR (historical/empirical): **{pct(m['var95_hist'])}**

**Interpretation (suggested wording):**  
With daily volatility of **{pct(m['vol'])}**, the **95% one-day downside** is around **{pct(m['var95_param'])}** on a parametric basis (historical: **{pct(m['var95_hist'])}**). This indicates that on roughly 1 in 20 days, day-ahead prices fall by more than that amount. Seasonal spikes and occasional negative prices reflect renewable variability and demand/weather dynamics — key risks for trading and hedging decisions at Trianel.

## Charts
![Daily Prices]({price_chart.name})

![Histogram of Daily Returns]({hist_chart.name})

*Generated by risk_snapshot.py*
"""
    md_path.write_text(content, encoding="utf-8")

# ---------- CLI ----------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True, help="Path to SMARD CSV (hourly day-ahead DE/LU)")
    ap.add_argument("--year", type=int, default=None, help="Filter to a specific year, e.g., 2024")
    ap.add_argument("--outdir", default="out", help="Output folder")
    args = ap.parse_args()

    csv_path = Path(args.csv)
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    hourly = load_smard_prices(csv_path)
    daily = compute_daily_series(hourly, year=args.year)
    metrics = compute_metrics(daily)

    # Save data
    daily.to_csv(outdir / "daily_prices.csv", index=True)
    metrics["daily_df"].to_csv(outdir / "daily_with_returns.csv", index=True)

    # Plots
    p1 = plot_price_trend(daily, outdir, title_suffix=f"({args.year})" if args.year else "(All data)")
    p2 = plot_return_hist(metrics["daily_df"], outdir)

    # Summary
    write_summary(outdir / "summary.md", args.year or daily.index[0].year, metrics, p1, p2)

    print("Done.")
    print(f"- Daily prices: {outdir / 'daily_prices.csv'}")
    print(f"- Daily w/ returns: {outdir / 'daily_with_returns.csv'}")
    print(f"- Price chart: {p1}")
    print(f"- Returns histogram: {p2}")
    print(f"- Summary: {outdir / 'summary.md'}")

if __name__ == "__main__":
    main()
