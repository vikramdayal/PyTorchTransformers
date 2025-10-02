#!/usr/bin/env python3
# generate_tabular_data.py
import argparse
import math
import random
from typing import List, Tuple
import numpy as np
import pandas as pd

def iso_utc(ts: pd.Timestamp) -> str:
    if ts.tzinfo is None:
        return ts.tz_localize("UTC").isoformat()
    else:
        return ts.tz_convert("UTC").isoformat()
    
def sample_zipf(categories: List[str], size: int, a: float = 1.3, rng=None) -> List[str]:
    """Sample categories with a Zipf-like bias (head-heavy)."""
    rng = rng or np.random.default_rng()
    ranks = np.arange(1, len(categories) + 1)
    weights = 1 / np.power(ranks, a)
    weights = weights / weights.sum()
    idx = rng.choice(len(categories), size=size, p=weights)
    return [categories[i] for i in idx]

def make_time_index(start: str, periods: int, avg_gap_seconds: int, jitter_frac: float, rng) -> pd.DatetimeIndex:
    """
    Create an increasing time index with an average gap and randomness.
    """
    t0 = pd.Timestamp(start)
    if t0.tzinfo is None:
        t0 = t0.tz_localize("UTC")
    else:
        t0 = t0.tz_convert("UTC")
    gaps = rng.normal(loc=avg_gap_seconds, scale=max(1, int(avg_gap_seconds * jitter_frac)), size=periods)
    gaps = np.clip(gaps, 1, None).astype(int)
    times = [t0]
    for g in gaps[:-1]:
        times.append(times[-1] + pd.Timedelta(seconds=int(g)))
    return pd.DatetimeIndex(times, tz="UTC")

def gen_source_series(
    source_id: str,
    n_rows: int,
    start: str,
    avg_gap_s: int,
    rng: np.random.Generator,
    str1_vals: List[str],
    str2_vals: List[str],
    unseen_str1_test: List[str],
    frac_for_test_unseen: float,
) -> pd.DataFrame:
    # timestamps
    ts = make_time_index(start, n_rows, avg_gap_s, jitter_frac=0.35, rng=rng)
    df = pd.DataFrame({"timestamp": ts})

    # categories
    df["source"] = source_id
    df["str1"] = sample_zipf(str1_vals, n_rows, a=1.3, rng=rng)
    df["str2"] = sample_zipf(str2_vals, n_rows, a=1.1, rng=rng)

    # introduce some unseen str1 ONLY in the *tail* (future) to test UNK handling
    k_unseen = int(frac_for_test_unseen * n_rows)
    if unseen_str1_test and k_unseen > 0:
        tail_idx = np.arange(n_rows - k_unseen, n_rows)
        inject_idx = rng.choice(tail_idx, size=min(len(tail_idx), len(unseen_str1_test)), replace=False)
        for i, ridx in enumerate(inject_idx):
            df.at[ridx, "str1"] = unseen_str1_test[i % len(unseen_str1_test)]

    # numeric processes: seasonality + drift + noise; params per source
    # base biases per source to create heterogeneity
    base1, base2, base3 = rng.normal(0.0, 1.0, 3)
    drift1, drift2, drift3 = rng.normal(0.0, 0.0008, 3)  # small drift
    noise_scales = np.abs(rng.normal(1.0, 0.2, 3)) + 0.3

    hours = df["timestamp"].dt.hour.values
    mins  = df["timestamp"].dt.minute.values
    tod = hours + mins / 60.0
    # daily seasonality
    season = np.sin(2 * np.pi * tod / 24.0)
    season2 = np.cos(2 * np.pi * tod / 24.0)

    # category effects
    str1_hash = df["str1"].apply(lambda s: (hash(s) % 17) / 17.0 - 0.5).values
    str2_hash = df["str2"].apply(lambda s: (hash(s) % 13) / 13.0 - 0.5).values

    # Random walks with seasonality and category effects
    num1 = []
    num2 = []
    num3 = []
    x1, x2, x3 = base1, base2, base3
    for i in range(n_rows):
        eps1 = rng.normal(0, noise_scales[0])
        eps2 = rng.normal(0, noise_scales[1])
        eps3 = rng.normal(0, noise_scales[2])

        x1 = x1 + drift1 + 0.25 * season[i] + 0.10 * str1_hash[i] + eps1
        x2 = x2 + drift2 + 0.20 * season2[i] + 0.12 * str2_hash[i] + eps2
        x3 = x3 + drift3 + 0.15 * season[i] - 0.08 * str1_hash[i] + 0.06 * str2_hash[i] + eps3

        num1.append(x1)
        num2.append(x2)
        num3.append(x3)

    df["num1"] = np.array(num1, dtype="float32")
    df["num2"] = np.array(num2, dtype="float32")
    df["num3"] = np.array(num3, dtype="float32")
    return df

def make_labels(df: pd.DataFrame, imbalance: float, rng: np.random.Generator) -> pd.Series:
    """
    Build a probabilistic binary label with controllable base rate (imbalance).
    imbalance ~ desired positive rate in [0.05, 0.95].
    """
    # normalize numerics
    X = df[["num1", "num2", "num3"]].astype(float).copy()
    X = (X - X.mean()) / (X.std(ddof=0) + 1e-6)

    hour = df["timestamp"].dt.hour.astype(float).values
    hour_sin = np.sin(2 * np.pi * hour / 24.0)
    hour_cos = np.cos(2 * np.pi * hour / 24.0)

    s_hash = df["source"].apply(lambda s: (hash(s) % 11) / 11.0 - 0.5).values
    c1_hash = df["str1"].apply(lambda s: (hash(s) % 7) / 7.0 - 0.5).values
    c2_hash = df["str2"].apply(lambda s: (hash(s) % 5) / 5.0 - 0.5).values

    # linear logit with interactions
    logit = (
        1.2 * X["num1"].values
        - 0.7 * X["num2"].values
        + 0.9 * X["num3"].values
        + 0.8 * hour_sin
        - 0.4 * hour_cos
        + 0.6 * s_hash
        + 0.5 * c1_hash
        - 0.3 * c2_hash
        + rng.normal(0, 0.7, size=len(df))  # noise
    )

    # shift logit to achieve the target base-rate
    # target prob p => shift = log(p/(1-p)) - mean(logit)
    p = np.clip(imbalance, 0.05, 0.95)
    target_logit = math.log(p / (1 - p))
    shift = target_logit - np.mean(logit)
    logit_adj = logit + shift

    probs = 1 / (1 + np.exp(-logit_adj))
    y = rng.binomial(1, probs)
    return pd.Series(y, index=df.index, dtype="int64")

def generate_dataset(
    total_rows: int,
    n_sources: int,
    start: str,
    avg_gap_s: int,
    str1_card: int,
    str2_card: int,
    unseen_str1_in_test: int,
    test_ratio: float,
    imbalance: float,
    seed: int,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    rows_per_src = [total_rows // n_sources] * n_sources
    rows_per_src[-1] += total_rows - sum(rows_per_src)

    sources = [f"S{i+1}" for i in range(n_sources)]
    str1_vals = [f"A{i}" for i in range(str1_card)]
    str2_vals = [f"B{i}" for i in range(str2_card)]
    unseen_str1 = [f"NEW{i}" for i in range(unseen_str1_in_test)]

    frames = []
    for i, src in enumerate(sources):
        # slight stagger in start times per source
        start_i = (pd.Timestamp(start) + pd.Timedelta(minutes=15 * i)).isoformat()
        frames.append(
            gen_source_series(
                source_id=src,
                n_rows=rows_per_src[i],
                start=start_i,
                avg_gap_s=avg_gap_s,
                rng=rng,
                str1_vals=str1_vals,
                str2_vals=str2_vals,
                unseen_str1_test=unseen_str1,
                frac_for_test_unseen=0.05,  # inject ~5% at the tail
            )
        )
    df = pd.concat(frames, ignore_index=True).sort_values("timestamp").reset_index(drop=True)

    # labels
    df["label"] = make_labels(df, imbalance=imbalance, rng=rng)

    # ensure ISO UTC string for CSV (optional; model can parse without)
    df["timestamp"] = df["timestamp"].apply(iso_utc)

    # time-respecting split
    split_idx = int((1.0 - test_ratio) * len(df))
    train_df = df.iloc[:split_idx].reset_index(drop=True)
    test_df = df.iloc[split_idx:].reset_index(drop=True)
    return train_df, test_df

def main():
    ap = argparse.ArgumentParser(description="Generate synthetic tabular train/test for TabTransformer/XGBoost.")
    ap.add_argument("--rows", type=int, default=200_000, help="Total rows across all sources.")
    ap.add_argument("--sources", type=int, default=5, help="Number of distinct sources.")
    ap.add_argument("--start", type=str, default="2024-01-01T00:00:00", help="Start timestamp (UTC).")
    ap.add_argument("--avg_gap_s", type=int, default=60, help="Average seconds between rows per source.")
    ap.add_argument("--str1_card", type=int, default=30, help="Cardinality of str1.")
    ap.add_argument("--str2_card", type=int, default=10, help="Cardinality of str2.")
    ap.add_argument("--unseen_str1_test", type=int, default=4, help="How many *new* str1 values appear only in test.")
    ap.add_argument("--test_ratio", type=float, default=0.2, help="Fraction of rows for test (time tail).")
    ap.add_argument("--imbalance", type=float, default=0.35, help="Approx positive rate for label (0.05..0.95).")
    ap.add_argument("--seed", type=int, default=42, help="Random seed.")
    ap.add_argument("--train_csv", type=str, default="train.csv")
    ap.add_argument("--test_csv", type=str, default="test.csv")
    args = ap.parse_args()

    train_df, test_df = generate_dataset(
        total_rows=args.rows,
        n_sources=args.sources,
        start=args.start,
        avg_gap_s=args.avg_gap_s,
        str1_card=args.str1_card,
        str2_card=args.str2_card,
        unseen_str1_in_test=args.unseen_str1_test,
        test_ratio=args.test_ratio,
        imbalance=args.imbalance,
        seed=args.seed,
    )

    # Save
    train_df.to_csv(args.train_csv, index=False)
    test_df.to_csv(args.test_csv, index=False)

    # Quick summary
    def summary(df: pd.DataFrame, name: str):
        pos_rate = df["label"].mean()
        print(f"{name}: rows={len(df):,}, positives={pos_rate:.3f}, time [{df['timestamp'].iloc[0]} → {df['timestamp'].iloc[-1]}]")
        print(f"  sources={df['source'].nunique()}, str1={df['str1'].nunique()} (train head: {df['str1'].head(3).tolist()})")

    summary(train_df, "train")
    summary(test_df, "test")

if __name__ == "__main__":
    main()
