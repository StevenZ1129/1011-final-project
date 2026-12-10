"""Analyze completed span-transfer runs without fitting any models.

Copy to src/ and run: python3 -I src/analyze_span_transfer.py
Outputs go to outputs/span_transfer/dev/analysis/ by default.
All analyses concern D (2018); no test-set predictions are read or generated.
The default focus, 2015Q3, was chosen after inspecting D and is exploratory.
"""

import argparse
import hashlib
import json
import os
import tempfile
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "span-transfer-mpl"))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


CONTROL = "all_P_random"
METRICS = ["MSE", "MAE", "IC", "worst_month_MSE"]


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def finish(fig, path):
    fig.tight_layout()
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def quarterly_analysis(panel, runs, quarters, output, zero_mse):
    pool = panel.loc[panel["role"].eq("P")].copy()
    pool["quarter"] = pool["date"].dt.to_period("Q").astype(str)
    rows = []
    for q, data in pool.groupby("quarter"):
        symbol_shares = data["symbol"].value_counts(normalize=True)
        sector_shares = data["sector"].value_counts(normalize=True)
        rows.append({
            "cohort": q, "available_rows": len(data),
            "trading_days": data["date"].nunique(),
            "available_symbols": data["symbol"].nunique(),
            "available_news_share": data["has_news"].mean(),
            "available_mean_vol20": data["volatility_20d"].mean(),
            "available_mean_abs_y": data["y"].abs().mean(),
            "available_y_std": data["y"].std(),
            "available_abs_y_q95": data["y"].abs().quantile(0.95),
            "available_symbol_hhi": (symbol_shares ** 2).sum(),
            "available_sector_hhi": (sector_shares ** 2).sum(),
        })
    selected_metrics = ["mean_vol20", "news_share", "mean_abs_y", "symbols",
                        "symbol_hhi", "sector_hhi", "top20_symbol_share"]
    grouped = runs.groupby("cohort")
    performance = grouped[METRICS].agg(["mean", "std"])
    performance.columns = [f"{key}_{stat}" for key, stat in performance.columns]
    selected = grouped[selected_metrics].mean().add_prefix("selected_")
    table = pd.DataFrame(rows).set_index("cohort").join(performance).join(selected).loc[quarters]
    table["recency_order"] = np.arange(1, len(quarters) + 1)
    baseline = runs[runs["cohort"].eq(CONTROL)].set_index("seed")
    paired = []
    for q in quarters:
        data = runs[runs["cohort"].eq(q)].set_index("seed")
        delta = data["MSE"] - baseline["MSE"]
        paired.append({"cohort": q, "paired_MSE_delta_mean": delta.mean(),
                       "paired_MSE_delta_std": delta.std(),
                       "wins": int((delta < 0).sum()), "n_pairs": len(delta)})
    table = table.join(pd.DataFrame(paired).set_index("cohort"))
    table.to_csv(output / "quarter_characteristics_and_performance.csv")

    x = np.arange(len(quarters))
    fig, axes = plt.subplots(2, 1, figsize=(12, 8), sharex=True)
    axes[0].errorbar(x, table["MSE_mean"], yerr=table["MSE_std"],
                     fmt="o-", capsize=3, label="Quarter subset: mean +/- seed SD")
    axes[0].axhline(baseline["MSE"].mean(), color="tab:orange", ls="--",
                    label="All-P random: mean")
    axes[0].axhline(zero_mse, color="black", ls=":", label="Predict zero")
    axes[0].set_ylabel("D MSE (percentage-point squared)")
    axes[0].set_title("Span transfer to 2018: 20,000 distinct rows per fit")
    axes[0].legend(fontsize=9, loc="lower left", bbox_to_anchor=(0, 0.08))
    axes[1].errorbar(x, table["paired_MSE_delta_mean"],
                     yerr=table["paired_MSE_delta_std"], fmt="o", capsize=3)
    axes[1].axhline(0, color="black", lw=1)
    axes[1].set_ylabel("Paired MSE delta vs all-P random")
    axes[1].set_title("Negative favors quarter; error bars are seed SD, not confidence intervals")
    axes[1].set_xticks(x, quarters, rotation=60, ha="right")
    finish(fig, output / "fig_quarter_performance.png")

    characteristics = [
        ("recency_order", "Recency order (larger = newer)"),
        ("selected_mean_vol20", "Selected mean 20-day volatility"),
        ("selected_news_share", "Selected news-day share"),
        ("selected_mean_abs_y", "Selected mean absolute target (pp)"),
        ("selected_sector_hhi", "Selected sector concentration (HHI)"),
        ("available_y_std", "Quarter target SD (pp)"),
    ]
    correlations = []
    fig, axes = plt.subplots(2, 3, figsize=(14, 8))
    for ax, (feature, label) in zip(axes.flat, characteristics):
        rho = table[feature].rank().corr(table["MSE_mean"].rank())
        correlations.append({"feature": feature, "spearman_rho": rho,
                             "n_quarters": len(table), "outcome": "quarter_mean_D_MSE"})
        ax.scatter(table[feature], table["MSE_mean"], s=35)
        for q in ["2015Q3", "2016Q4"]:
            if q in table.index:
                ax.annotate(q, (table.loc[q, feature], table.loc[q, "MSE_mean"]), fontsize=8)
        ax.set_xlabel(label)
        ax.set_ylabel("Mean D MSE")
        ax.set_title(f"Descriptive Spearman rho = {rho:.3f}")
    fig.suptitle("Twenty quarter cohorts; associations are exploratory, not causal", y=1.02)
    finish(fig, output / "fig_quarter_characteristics.png")
    pd.DataFrame(correlations).to_csv(output / "descriptive_correlations.csv", index=False)

    composition = (pool.groupby(["quarter", "sector"]).size()
                   / pool.groupby("quarter").size()).rename("available_share").reset_index()
    composition.to_csv(output / "quarter_sector_composition.csv", index=False)
    return table, baseline


def error_analysis(runs, truth, input_dir, output, focus, seeds):
    y = truth["y"].to_numpy()
    row_ids = truth["panel_row"].to_numpy()
    months = pd.to_datetime(truth["date"]).dt.to_period("M").astype(str).to_numpy()
    distributions, monthly, buckets, per_seed = [], [], [], []
    quantiles = [0.5, 0.75, 0.9, 0.95, 0.99, 0.999, 1.0]
    bucket_names = ["0-50%", "50-90%", "90-99%", "99-100%"]
    quantile_edges = [0.5, 0.9, 0.99]
    for seed in seeds:
        predictions = {}
        for cohort in [CONTROL, focus]:
            path = input_dir / "individual_runs" / f"{cohort}_seed{seed}.npz"
            with np.load(path, allow_pickle=False) as values:
                if not np.array_equal(values["dev_panel_rows"], row_ids):
                    raise ValueError(f"Development row order mismatch: {path}")
                pred = values["dev_predictions"].copy()
            if len(pred) != len(y) or not np.isfinite(pred).all():
                raise ValueError(f"Invalid development predictions: {path}")
            predictions[cohort] = pred
            error = pred - y
            actual_mse = float(np.mean(error ** 2))
            recorded = runs[(runs["cohort"] == cohort) & (runs["seed"] == seed)]
            if not np.isclose(actual_mse, recorded.iloc[0]["MSE"], rtol=1e-6):
                raise ValueError(f"Saved predictions do not match recorded MSE: {path}")
            values_q = np.quantile(np.abs(error), quantiles)
            for q, value in zip(quantiles, values_q):
                distributions.append({"seed": seed, "cohort": cohort,
                                      "quantile": q, "absolute_error_pp": value})
            for month in np.unique(months):
                mask = months == month
                monthly.append({"seed": seed, "cohort": cohort, "month": month,
                                "MSE": np.mean(error[mask] ** 2),
                                "MAE": np.mean(np.abs(error[mask]))})
            per_seed.append({"seed": seed, "cohort": cohort,
                             "MSE": actual_mse, "MAE": np.mean(np.abs(error)),
                             "bias_pp": error.mean(), "prediction_sd_pp": pred.std(),
                             "target_sd_pp": y.std()})

        base_error = predictions[CONTROL] - y
        focus_error = predictions[focus] - y
        delta_sq = focus_error ** 2 - base_error ** 2
        delta_abs = np.abs(focus_error) - np.abs(base_error)
        # Shared buckets are defined by the control's errors, separately per seed.
        # They describe where loss changes occur, not a deployable selection rule.
        boundaries = np.quantile(np.abs(base_error), quantile_edges)
        membership = np.searchsorted(boundaries, np.abs(base_error), side="right")
        for bucket, name in enumerate(bucket_names):
            mask = membership == bucket
            if not mask.any():
                raise ValueError("An error bucket is empty; inspect tied control errors.")
            buckets.append({
                "seed": seed, "bucket": name, "rows": int(mask.sum()),
                "fraction": mask.mean(),
                "control_MSE": np.mean(base_error[mask] ** 2),
                "focus_MSE": np.mean(focus_error[mask] ** 2),
                "MSE_delta_within_bucket": delta_sq[mask].mean(),
                "MSE_delta_contribution": delta_sq[mask].sum() / len(y),
                "MAE_delta_contribution": delta_abs[mask].sum() / len(y),
            })
        seed_buckets = [r for r in buckets if r["seed"] == seed]
        if not np.isclose(sum(r["MSE_delta_contribution"] for r in seed_buckets), delta_sq.mean()):
            raise ValueError("MSE contribution decomposition failed.")
        if not np.isclose(sum(r["MAE_delta_contribution"] for r in seed_buckets), delta_abs.mean()):
            raise ValueError("MAE contribution decomposition failed.")

    distributions = pd.DataFrame(distributions)
    monthly = pd.DataFrame(monthly)
    buckets = pd.DataFrame(buckets)
    distributions.to_csv(output / "error_quantiles_per_seed.csv", index=False)
    monthly.to_csv(output / "monthly_metrics_per_seed.csv", index=False)
    buckets.to_csv(output / "error_bucket_contributions_per_seed.csv", index=False)
    pd.DataFrame(per_seed).to_csv(output / "focus_prediction_diagnostics.csv", index=False)
    bucket_summary = buckets.groupby("bucket").agg(
        fraction=("fraction", "mean"),
        MSE_delta_contribution=("MSE_delta_contribution", "mean"),
        MSE_delta_contribution_sd=("MSE_delta_contribution", "std"),
        MAE_delta_contribution=("MAE_delta_contribution", "mean"),
        MAE_delta_contribution_sd=("MAE_delta_contribution", "std"),
    ).loc[bucket_names]
    bucket_summary.to_csv(output / "error_bucket_contributions.csv")

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    for cohort in [CONTROL, focus]:
        grouped = distributions[distributions["cohort"] == cohort].groupby("quantile")["absolute_error_pp"]
        axes[0].plot(np.arange(len(quantiles)), grouped.mean().loc[quantiles], "o-", label=cohort)
    axes[0].set_xticks(np.arange(len(quantiles)), [f"{q * 100:g}%" for q in quantiles], rotation=45)
    axes[0].set_xlabel("Absolute-error quantile within each seed")
    axes[0].set_ylabel("Absolute error (percentage points)")
    axes[0].set_yscale("log")
    axes[0].set_title("Quantiles averaged across seeds, not ensemble predictions")
    axes[0].legend()
    pivot = monthly.pivot(index=["seed", "month"], columns="cohort", values="MSE")
    monthly_delta = (pivot[focus] - pivot[CONTROL]).groupby("month").agg(["mean", "std"])
    monthly_delta.to_csv(output / "monthly_paired_MSE_difference.csv")
    axes[1].bar(np.arange(len(monthly_delta)), monthly_delta["mean"],
                yerr=monthly_delta["std"], capsize=3)
    axes[1].axhline(0, color="black", lw=1)
    axes[1].set_xticks(np.arange(len(monthly_delta)), monthly_delta.index, rotation=60, ha="right")
    axes[1].set_ylabel("Paired MSE delta (mean +/- seed SD)")
    axes[1].set_title(f"{focus} minus all-P random by evaluation month")
    finish(fig, output / "fig_focus_errors_and_months.png")

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    for ax, metric in zip(axes, ["MSE", "MAE"]):
        ax.bar(np.arange(4), bucket_summary[f"{metric}_delta_contribution"],
               yerr=bucket_summary[f"{metric}_delta_contribution_sd"], capsize=3)
        ax.axhline(0, color="black", lw=1)
        ax.set_xticks(np.arange(4), bucket_names)
        ax.set_xlabel("Control absolute-error percentile bucket")
        ax.set_ylabel(f"Contribution to overall {metric} delta")
        ax.set_title(f"{focus} minus control: mean +/- seed SD")
    finish(fig, output / "fig_error_contributions.png")
    return bucket_summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--input-dir", type=Path)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--focus-quarter", default="2015Q3")
    args = parser.parse_args()
    root = args.repo_root.expanduser().resolve()
    input_dir = args.input_dir.expanduser().resolve() if args.input_dir else root / "outputs/span_transfer/dev"
    output = args.output_dir.expanduser().resolve() if args.output_dir else input_dir / "analysis"
    if output == input_dir:
        parser.error("Analysis output must differ from the training output directory.")
    config = json.loads((input_dir / "config.json").read_text())
    contract = config["contract"]
    if contract["evaluation_role"] != "D" or contract["smoke"]:
        raise ValueError("Use completed development runs, not smoke or test results.")
    panel_path = root / "data/interim/panel.parquet"
    if sha256(panel_path) != contract["panel_sha256"]:
        raise ValueError("Panel hash differs from the training input.")
    quarters, seeds = contract["quarters"], contract["seeds"]
    if args.focus_quarter not in quarters:
        parser.error("Focus quarter is absent from this experiment.")
    runs = pd.read_csv(input_dir / "runs.csv")
    expected = {(cohort, seed) for cohort in quarters + [CONTROL] for seed in seeds}
    if runs.duplicated(["cohort", "seed"]).any() or set(zip(runs["cohort"], runs["seed"])) != expected:
        raise ValueError("Duplicate or incomplete cohort-by-seed results.")
    if not runs["n_train"].eq(contract["samples"]).all():
        raise ValueError("Inconsistent sample budgets.")
    truth = pd.read_csv(input_dir / "dev_row_manifest.csv")
    if not pd.to_datetime(truth["date"]).dt.year.eq(2018).all():
        raise ValueError("Development predictions must refer only to 2018.")
    if not np.isfinite(truth["y"]).all():
        raise ValueError("Invalid development targets.")
    panel = pd.read_parquet(panel_path)
    panel["date"] = pd.to_datetime(panel["date"])
    ids = truth["panel_row"].to_numpy()
    actual = panel.iloc[ids]
    if (not actual["role"].eq("D").all()
            or not np.allclose(actual["y"].to_numpy(), truth["y"].to_numpy(), rtol=1e-6)
            or not np.array_equal(actual["symbol"].to_numpy(), truth["symbol"].to_numpy())
            or not np.array_equal(actual["date"].to_numpy(), pd.to_datetime(truth["date"]).to_numpy())):
        raise ValueError("Development manifest does not match the identified panel.")
    output.mkdir(parents=True, exist_ok=True)
    zero_mse = float(np.mean(truth["y"].to_numpy() ** 2))
    table, baseline = quarterly_analysis(panel, runs, quarters, output, zero_mse)
    buckets = error_analysis(runs, truth, input_dir, output, args.focus_quarter, seeds)
    notes = {
        "analysis_script_sha256": sha256(Path(__file__).resolve()),
        "runs_sha256": sha256(input_dir / "runs.csv"),
        "panel_sha256": contract["panel_sha256"],
        "focus_quarter": args.focus_quarter,
        "focus_was_selected_after_development_inspection": True,
        "zero_dev_MSE": zero_mse,
        "control_mean_MSE": float(baseline["MSE"].mean()),
        "error_bars": "SD across training/subsampling seeds; not temporal confidence intervals",
        "feature_correlations": "20 cohort-level descriptive associations; no causal or significance claims",
        "error_buckets": "Defined by control absolute errors separately per seed; contributions sum to total loss delta",
        "multiplicity": "Twenty quarters inspected; no confirmatory claim for the selected best quarter",
        "comparability": "All subsets use the same globally P-fitted preprocessing; companies and market regimes differ across quarters",
    }
    (output / "analysis_config.json").write_text(json.dumps(notes, indent=2), encoding="utf-8")
    print("Analysis completed. No models were fitted or test predictions evaluated.")
    print("\nQuarter results (negative delta favors the quarter):")
    print(table[["MSE_mean", "paired_MSE_delta_mean", "wins"]].to_string())
    print(f"\nFocus-quarter error contributions: {args.focus_quarter}")
    print(buckets.to_string())
    print(f"\nAll-P random mean MSE: {baseline['MSE'].mean():.6f}")
    print(f"Predict-zero MSE: {zero_mse:.6f}")
    print("Interpret all correlations and focus-quarter diagnostics as exploratory.")
    print(f"Saved tables and four figures to: {output}")


if __name__ == "__main__":
    main()
