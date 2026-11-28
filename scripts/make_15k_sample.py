"""Create the 15,000-record extract used in this project from the full Kaggle file.

Source: Shenoy, K. (2020). Credit Card Transactions Fraud Detection Dataset. Kaggle.
        https://www.kaggle.com/datasets/kartik2112/fraud-detection   (use fraudTrain.csv)

The earliest N transactions by timestamp are kept (stable sort), matching what
`src/data_pipeline.py::prepare_dataset` does, so retraining from the full file or from
this extract gives identical results.

Usage:
    python scripts/make_15k_sample.py --input data/raw/fraudTrain.csv --output data/raw/fraud_transactions_15k.csv
"""
import argparse

import pandas as pd


def main():
    ap = argparse.ArgumentParser(description="Extract the earliest N transactions by timestamp")
    ap.add_argument("--input", default="fraudTrain.csv", help="Full Kaggle fraudTrain.csv")
    ap.add_argument("--output", default="fraud_transactions_15k.csv")
    ap.add_argument("--n", type=int, default=15_000)
    args = ap.parse_args()

    df = pd.read_csv(args.input)
    df["trans_date_trans_time"] = pd.to_datetime(df["trans_date_trans_time"])
    sample = (df.sort_values("trans_date_trans_time", kind="stable")   # stable: ties keep file order
                .iloc[: args.n].reset_index(drop=True))
    sample.to_csv(args.output, index=False)

    t = sample["trans_date_trans_time"]
    print(f"Wrote {len(sample):,} rows to {args.output} | {t.min()} -> {t.max()} | "
          f"fraud cases: {int(sample['is_fraud'].sum())} ({sample['is_fraud'].mean():.4%})")


if __name__ == "__main__":
    main()
