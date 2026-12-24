"""Split the raw CSV into train / validation / test (60/20/20, seed 42).

OntoKG is built on train + validation; the test set is held out.

Input : the raw CSV (RAW_DATA_CSV in pipeline_config.py)
Output: data_split/train.csv, val.csv, test.csv
        data_split/trainval.csv  (train + val, used to build OntoKG)

Usage:
    python main.py --stage split
"""
import os
import argparse
import numpy as np
import pandas as pd


def split_dataset(
    csv_path: str,
    out_dir: str = "./data_split",
    val_ratio: float = 0.2,
    test_ratio: float = 0.2,
    seed: int = 42,
):
    os.makedirs(out_dir, exist_ok=True)
    df = pd.read_csv(csv_path)
    n = len(df)
    print(f"Number of articles: {n}")

    # Assign article_id before splitting, from the row index, so that an article has the
    # same id in every file and in OntoKG, and test ids never appear in the graph.
    if "article_id" not in df.columns:
        df.insert(0, "article_id", [f"art_{i:06d}" for i in range(n)])

    rng = np.random.RandomState(seed)
    perm = rng.permutation(n)

    n_test  = int(n * test_ratio)
    n_val   = int(n * val_ratio)
    n_train = n - n_val - n_test

    train_idx = perm[:n_train]
    val_idx   = perm[n_train:n_train + n_val]
    test_idx  = perm[n_train + n_val:]

    df_train = df.iloc[train_idx].reset_index(drop=True)
    df_val   = df.iloc[val_idx].reset_index(drop=True)
    df_test  = df.iloc[test_idx].reset_index(drop=True)
    df_trainval = pd.concat([df_train, df_val], ignore_index=True)

    for name, d in [("train", df_train), ("val", df_val),
                    ("test", df_test), ("trainval", df_trainval)]:
        path = os.path.join(out_dir, f"{name}.csv")
        d.to_csv(path + ".tmp", index=False)
        os.replace(path + ".tmp", path)  # an interrupted run never leaves a partial CSV
        print(f"  {name:9s}: {len(d):6d} articles -> {path}")

    print("\nNote: OntoKG (modules 1-7) is built on trainval.csv (= train + val).")
    print("       test.csv has its own article ids and is NOT in the graph (inductive evaluation).")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default="./data/tintuc_gen_final.csv")
    ap.add_argument("--out", default="./data_split")
    ap.add_argument("--val_ratio", type=float, default=0.2)
    ap.add_argument("--test_ratio", type=float, default=0.2)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    split_dataset(args.csv, args.out, args.val_ratio, args.test_ratio, args.seed)
