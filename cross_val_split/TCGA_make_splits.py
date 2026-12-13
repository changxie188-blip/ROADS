#!/usr/bin/env python3
# Patient-level cross-validation split generation.
import argparse
import random
import shutil
from pathlib import Path

import pandas as pd


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tcga-name", default="PAAD")
    parser.add_argument("--csv-pth", default="")
    parser.add_argument("--out-pth", default="")
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--num-refolds", type=int, default=1)
    parser.add_argument("--start-refold", type=int, default=1)
    parser.add_argument("--suffix", default="")
    parser.add_argument("--suffix-template", default="")
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def normalize_suffix(suffix):
    if not suffix:
        return ""
    return suffix if suffix.startswith("_") else f"_{suffix}"


def load_patient_df(csv_pth):
    df = pd.read_csv(csv_pth)
    for col in ["case_id", "censorship"]:
        if col not in df.columns:
            raise ValueError(f"{csv_pth} is missing required column: {col}")
    df["case_id"] = df["case_id"].astype(str)
    df["censorship"] = df["censorship"].astype(int)

    inconsistent = (
        df[["case_id", "censorship"]]
        .drop_duplicates()
        .groupby("case_id")["censorship"]
        .nunique()
    )
    bad_cases = inconsistent[inconsistent > 1]
    if not bad_cases.empty:
        names = ", ".join(bad_cases.index[:10])
        raise ValueError(f"Cases with inconsistent censorship labels: {names}")

    return df, df[["case_id", "censorship"]].drop_duplicates("case_id").reset_index(drop=True)


def make_patient_folds(patient_df, folds, seed):
    rng = random.Random(seed)
    out = [[] for _ in range(folds)]

    for _censorship, sub in patient_df.groupby("censorship"):
        case_ids = sub["case_id"].astype(str).tolist()
        rng.shuffle(case_ids)
        for idx, case_id in enumerate(case_ids):
            out[idx % folds].append(case_id)

    for fold in out:
        rng.shuffle(fold)
    return out


def write_split_dir(df, patient_df, split_dir, folds, seed, overwrite=False):
    split_dir = Path(split_dir)
    if split_dir.exists() and overwrite:
        shutil.rmtree(split_dir)
    split_dir.mkdir(parents=True, exist_ok=True)

    all_cases = set(patient_df["case_id"].astype(str))
    summary_rows = []
    for fold_idx, val_cases in enumerate(folds):
        val_set = set(val_cases)
        train_cases = sorted(all_cases - val_set)
        val_cases = sorted(val_cases)

        leak = len(set(train_cases) & val_set)
        train_rows = df[df["case_id"].isin(train_cases)]
        val_rows = df[df["case_id"].isin(val_cases)]
        train_counts = (
            patient_df[patient_df["case_id"].isin(train_cases)]["censorship"]
            .value_counts()
            .sort_index()
            .to_dict()
        )
        val_counts = (
            patient_df[patient_df["case_id"].isin(val_cases)]["censorship"]
            .value_counts()
            .sort_index()
            .to_dict()
        )

        max_len = max(len(train_cases), len(val_cases))
        split_df = pd.DataFrame(
            {
                "train": train_cases + [None] * (max_len - len(train_cases)),
                "val": val_cases + [None] * (max_len - len(val_cases)),
            }
        )
        split_df.to_csv(split_dir / f"splits_{fold_idx}.csv", index=False)
        summary_rows.append(
            {
                "fold": fold_idx,
                "seed": seed,
                "train_patients": len(train_cases),
                "val_patients": len(val_cases),
                "train_rows": len(train_rows),
                "val_rows": len(val_rows),
                "train_censorship": train_counts,
                "val_censorship": val_counts,
                "case_leak": leak,
            }
        )

    summary_df = pd.DataFrame(summary_rows)
    summary_df.to_csv(split_dir / "split_summary.csv", index=False)
    if int(summary_df["case_leak"].sum()) != 0:
        raise RuntimeError(f"Case leakage detected in {split_dir}")
    print(f"[ok] wrote {split_dir}")
    print(summary_df.to_string(index=False))


def main():
    args = parse_args()
    script_dir = Path(__file__).resolve().parent
    repo = script_dir.parent

    csv_pth = Path(args.csv_pth) if args.csv_pth else repo / "dataset_csv" / f"{args.tcga_name}.csv"
    df, patient_df = load_patient_df(csv_pth)

    for refold_offset in range(args.num_refolds):
        refold_idx = args.start_refold + refold_offset
        seed = args.seed + refold_offset
        if args.suffix_template:
            suffix = args.suffix_template.format(idx=refold_idx, seed=seed)
        elif args.num_refolds > 1:
            suffix = f"refold{refold_idx}"
        else:
            suffix = args.suffix

        if args.out_pth:
            out_pth = Path(args.out_pth)
            if args.num_refolds > 1:
                out_pth = out_pth.with_name(out_pth.name + normalize_suffix(suffix))
        else:
            out_pth = (
                repo
                / "splits"
                / "survival"
                / "5foldcv"
                / f"{args.tcga_name}_41_val_patient{normalize_suffix(suffix)}"
            )

        folds = make_patient_folds(patient_df, args.folds, seed)
        write_split_dir(df, patient_df, out_pth, folds, seed, overwrite=args.overwrite)


if __name__ == "__main__":
    main()
