"""Train equal-size historical-quarter subsets and an all-P random control.

Copy this file to the repository's src/ directory. Examples:
    python3 -I src/run_span_transfer.py --smoke
    python3 -I src/run_span_transfer.py
    python3 -I src/run_span_transfer.py --resume

Defaults: 20 quarters, 20,000 distinct rows per subset, five seeds, and
the exact MLP/training configuration imported from run_selection.py.
Every fit starts afresh. Subsets stay fixed; reference gradients and GLISTER
reselection are not used. All evaluation is on D (2018), never on T.

Quarter membership follows the existing panel's feature date. Existing panel
purging is preserved; no additional internal-quarter boundary rows are removed.
Thus a quarter denotes a feature-date cohort, not a label-contained calendar
interval. This matches the supplied P audit and should be stated in the report.
"""

import argparse
import hashlib
import json
import platform
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import torch


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2), encoding="utf-8")
    temporary.replace(path)


@torch.no_grad()
def predict(model, values, batch_size=16384):
    return np.concatenate([
        model(torch.from_numpy(values[start:start + batch_size])).numpy()
        for start in range(0, len(values), batch_size)
    ])


def summarise(rows, output_dir, expected_runs):
    runs = pd.DataFrame(rows).sort_values(["seed", "cohort"])
    runs.to_csv(output_dir / "runs.csv", index=False)
    metrics = ["MSE", "MAE", "R2", "IC", "worst_month_MSE",
               "MSE_news_days", "train_seconds", "mean_abs_y", "mean_vol20",
               "news_share", "top20_symbol_share"]
    grouped = runs.groupby("cohort", sort=True)
    summary = grouped[metrics].agg(["mean", "std"])
    summary.columns = [f"{metric}_{stat}" for metric, stat in summary.columns]
    summary["n_seeds"] = grouped["seed"].nunique()
    summary.to_csv(output_dir / "summary_by_cohort.csv")

    baseline = runs[runs["cohort"].eq("all_P_random")].set_index("seed")
    paired = []
    for cohort, data in runs[~runs["cohort"].eq("all_P_random")].groupby("cohort"):
        joint = data.set_index("seed").join(
            baseline[["MSE", "MAE", "worst_month_MSE"]],
            rsuffix="_control", how="inner",
        )
        delta = joint["MSE"] - joint["MSE_control"]
        paired.append({
            "cohort": cohort,
            "n_pairs": len(joint),
            "mean_MSE_difference": delta.mean(),
            "std_MSE_difference": delta.std(ddof=1),
            "se_MSE_difference": delta.std(ddof=1) / np.sqrt(len(delta)),
            "seeds_better_than_control": int(delta.lt(0).sum()),
            "mean_MAE_difference": (joint["MAE"] - joint["MAE_control"]).mean(),
            "mean_worst_month_difference": (
                joint["worst_month_MSE"] - joint["worst_month_MSE_control"]
            ).mean(),
        })
    pd.DataFrame(paired).to_csv(output_dir / "paired_vs_all_P_random.csv", index=False)
    print(f"\nCompleted {len(runs)}/{expected_runs} runs.", flush=True)
    print(summary[["MSE_mean", "MSE_std", "n_seeds"]].to_string())
    print("Paired differences are descriptive; negative MSE differences are better.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", type=Path,
                        default=Path(__file__).resolve().parents[1])
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--samples", type=int, default=20000)
    parser.add_argument("--seeds", type=int, default=5,
                        help="Number of seeds, starting at zero (default: five).")
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--smoke", action="store_true",
                        help="Run first/last quarter plus control, one seed, 20 updates.")
    parser.add_argument("--resume", action="store_true",
                        help="Resume an identical configuration without rerunning completed fits.")
    args = parser.parse_args()
    if min(args.samples, args.seeds, args.threads) <= 0:
        parser.error("Samples, seeds, and threads must be positive.")

    root = args.repo_root.expanduser().resolve()
    source_dir = root / "src"
    if not (source_dir / "run_selection.py").is_file():
        parser.error("Cannot find src/run_selection.py; set --repo-root.")
    sys.path.insert(0, str(source_dir))
    from run_selection import CFG, FEATURES, PANEL, coverage, evaluate, load, train

    output_dir = (args.output_dir.expanduser().resolve() if args.output_dir else
                  root / "outputs/span_transfer" / ("smoke" if args.smoke else "dev"))
    cfg = dict(CFG)
    if args.smoke:
        cfg["steps"] = 20
    quarters = pd.period_range("2012Q1", "2016Q4", freq="Q").astype(str).tolist()
    selected_quarters = [quarters[0], quarters[-1]] if args.smoke else quarters
    seeds = [0] if args.smoke else list(range(args.seeds))
    contract = {
        "experiment": "span_transfer_dev",
        "samples": args.samples,
        "seeds": seeds,
        "quarters": selected_quarters,
        "training_config": cfg,
        "threads": args.threads,
        "smoke": args.smoke,
        "evaluation_role": "D",
        "evaluation_year": 2018,
        "sampling": "fixed uniform subset without replacement per fit",
        "training_batches": "sampled with replacement by the unchanged B train function",
        "reference_used": False,
        "reselection_used": False,
        "quarter_rule": "feature-date cohort; preserve existing panel purging",
        "preprocessing": "unchanged B load(); numeric scaling fitted on all P",
        "panel_sha256": sha256(Path(PANEL)),
        "source_sha256": {name: sha256(source_dir / name) for name in
                          ["run_selection.py", "build_panel.py", "price_features.py"]},
        "script_sha256": sha256(Path(__file__).resolve()),
        "versions": {"python": platform.python_version(), "numpy": np.__version__,
                     "pandas": pd.__version__, "torch": str(torch.__version__)},
    }
    config_path = output_dir / "config.json"
    if config_path.exists():
        existing = json.loads(config_path.read_text(encoding="utf-8"))
        if not args.resume:
            parser.error("Output already exists. Use --resume or a new --output-dir.")
        if existing["contract"] != contract:
            parser.error("Configuration, inputs, versions, or source files changed; use a new output directory.")
    else:
        if output_dir.exists() and any(output_dir.iterdir()):
            parser.error("Output directory is nonempty without a config; choose a new directory.")
        output_dir.mkdir(parents=True, exist_ok=True)
        write_json(config_path, {"contract": contract,
                                 "created_at": datetime.now(timezone.utc).isoformat()})

    torch.set_num_threads(args.threads)
    started = time.perf_counter()
    df, X, y = load()
    pool_idx = np.flatnonzero(df["role"].eq("P").to_numpy())
    dev_idx = np.flatnonzero(df["role"].eq("D").to_numpy())
    if len(pool_idx) != 509957 or not len(dev_idx):
        raise ValueError("Unexpected P size or missing D rows.")
    if set(df.iloc[dev_idx]["date"].dt.year) != {2018}:
        raise ValueError("Development data must contain only 2018.")
    if df.iloc[pool_idx].duplicated(["symbol", "date"]).any():
        raise ValueError("Duplicate stock-day keys in P.")
    used = np.concatenate([pool_idx, dev_idx])
    if not np.isfinite(X[used]).all() or not np.isfinite(y[used]).all():
        raise ValueError("Non-finite training/development inputs or targets.")
    labels = df["date"].dt.to_period("Q").astype(str).to_numpy()
    available = {q: pool_idx[labels[pool_idx] == q] for q in quarters}
    if any(len(indices) < args.samples for indices in available.values()):
        raise ValueError("At least one quarter has fewer rows than --samples.")
    cohorts = {"all_P_random": pool_idx,
               **{q: available[q] for q in selected_quarters}}
    # Row positions refer to the unchanged, SHA-256-identified input panel.
    manifest = df.iloc[pool_idx][["symbol", "date"]].copy()
    manifest.insert(0, "panel_row", pool_idx)
    manifest["quarter"] = labels[pool_idx]
    manifest.to_csv(output_dir / "pool_row_manifest.csv", index=False)
    pd.DataFrame({"panel_row": dev_idx, "symbol": df.iloc[dev_idx]["symbol"].to_numpy(),
                  "date": df.iloc[dev_idx]["date"].to_numpy(), "y": y[dev_idx]}) \
        .to_csv(output_dir / "dev_row_manifest.csv", index=False)
    write_json(output_dir / "data_info.json", {
        "pool_rows": len(pool_idx), "dev_rows": len(dev_idx),
        "quarter_rows": {q: len(indices) for q, indices in available.items()},
        "input_dimension": X.shape[1], "numeric_features": list(FEATURES),
        "load_and_validation_seconds": time.perf_counter() - started,
        "zero_dev_metrics": evaluate(df, dev_idx, np.zeros(len(dev_idx))),
    })
    run_dir = output_dir / "individual_runs"
    run_dir.mkdir(exist_ok=True)
    rows = []
    expected_runs = len(seeds) * len(cohorts)
    print(f"Plan: {len(cohorts)} cohorts x {len(seeds)} seeds = {expected_runs} fits.")
    print(f"Each fit: {args.samples:,} distinct rows, {cfg['steps']} updates, batch {cfg['batch']}.")
    print("Evaluation: D (2018). No reference gradients or test-set evaluation.", flush=True)
    for seed in seeds:
        for cohort, candidates in cohorts.items():
            stem = run_dir / f"{cohort}_seed{seed}"
            result_path = stem.with_suffix(".json")
            arrays_path = stem.with_suffix(".npz")
            if result_path.exists():
                if not arrays_path.is_file():
                    raise ValueError(f"Missing arrays for completed run: {stem}")
                rows.append(json.loads(result_path.read_text(encoding="utf-8")))
                print(f"Skipping completed fit: {cohort}, seed {seed}", flush=True)
                continue
            started = time.perf_counter()
            model, subset, history = train(
                X, y, candidates, method="random", budget=args.samples,
                ref_idx=None, seed=seed, cfg=cfg,
            )
            train_seconds = time.perf_counter() - started
            if len(subset) != args.samples or len(np.unique(subset)) != args.samples:
                raise ValueError("Training subset must contain exactly --samples distinct rows.")
            if not np.isin(subset, candidates).all() or history:
                raise ValueError("Unexpected sampling domain or reselection.")
            # Verify the selected indices against B's seeded sampling operation.
            expected = np.random.default_rng(seed).choice(candidates, args.samples, replace=False)
            if not np.array_equal(subset, expected):
                raise ValueError("Sampling no longer matches the shared B train function.")
            started = time.perf_counter()
            prediction = predict(model, X[dev_idx])
            if not np.isfinite(prediction).all():
                raise ValueError("Non-finite development predictions.")
            row = {
                "cohort": cohort, "seed": seed, "method": "fixed_random_subset",
                "n_available": len(candidates), "n_train": len(subset),
                "budget_fraction_P": len(subset) / len(pool_idx),
                "budget_fraction_cohort": len(subset) / len(candidates),
                "steps": cfg["steps"], "batch": cfg["batch"],
                "train_seconds": train_seconds,
                **evaluate(df, dev_idx, prediction), **coverage(df, subset),
            }
            row["evaluation_seconds"] = time.perf_counter() - started
            np.savez_compressed(arrays_path, selected_panel_rows=subset,
                                dev_panel_rows=dev_idx, dev_predictions=prediction)
            write_json(result_path, row)
            rows.append(row)
            pd.DataFrame(rows).to_csv(output_dir / "runs_partial.csv", index=False)
            print(f"[{len(rows)}/{expected_runs}] {cohort}, seed {seed}: "
                  f"MSE={row['MSE']:.6f}, training={train_seconds:.1f}s", flush=True)
            del model
    summarise(rows, output_dir, expected_runs)
    print(f"Results saved to: {output_dir}")


if __name__ == "__main__":
    main()
