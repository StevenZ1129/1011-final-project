"""Compare Ridge with zero and saved MLP predictions on identical P subsets.

Copy into the repository's src/ directory, alongside run_selection.py and
diagnose_mlp_learning_curves.py. Example:
    python3 -I src/run_ridge_subset_diagnostic.py --mlp-dir PATH --validate-only
    python3 -I src/run_ridge_subset_diagnostic.py --mlp-dir PATH

Fit 15 deterministic Ridge models: five saved 20,000-row all-P random subsets,
each with alpha 1, 100 and 10000. Use B's feature matrix and P-only scaler. Ridge
uses an intercept and the Cholesky solver, in float64 for numerical stability.
Its objective is sum of squared errors + alpha * squared coefficient norm;
alpha is not numerically comparable with Adam weight decay. Training targets
are B's float32 targets converted to float64. Evaluation uses original panel
targets, as in B's evaluate(). No model is fitted on D and no R/T is evaluated.

Compare against zero predictions and the original-weight-decay MLP's saved
100/3000-update predictions. MLPs are not retrained. Alpha candidates are fixed;
the script does not automatically select a winner. All D comparisons remain
exploratory and are not independent test confirmation.

Original files are read only. Outputs use a fresh timestamped directory.
"""

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
from sklearn.linear_model import Ridge
from threadpoolctl import threadpool_limits


def clean_json(value):
    if isinstance(value, dict):
        return {key: clean_json(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [clean_json(item) for item in value]
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


def describe(shared, df, indices, prediction):
    result = shared.evaluate(df, indices, prediction)
    result.update(prediction_mean=float(np.mean(prediction)),
                  prediction_sd=float(np.std(prediction, ddof=0)))
    return result


def load_mlp(directory, df, dev, subsets, panel_hash, sha256):
    config_path = directory / "config.json"
    contract = json.loads(config_path.read_text())["contract"]
    if (contract["experiment"] != "mlp_learning_curve_diagnostic" or contract["smoke"]
            or contract["evaluation_role"] != "D" or contract["evaluation_year"] != 2018
            or contract["panel_sha256"] != panel_hash
            or contract["seeds"] != list(range(5))):
        raise ValueError("MLP source must be a matching full P/D learning-curve run.")
    rows_path = directory / "dev_rows.csv"
    rows = pd.read_csv(rows_path, parse_dates=["date"])
    if (not np.array_equal(rows.panel_row.to_numpy(), dev)
            or not np.array_equal(rows.symbol.to_numpy(), df.iloc[dev].symbol.to_numpy())
            or not np.array_equal(rows.date.to_numpy(), df.iloc[dev].date.to_numpy())):
        raise ValueError("MLP development row ordering differs from the panel.")
    selected_path = directory / "selected_rows.csv"
    selected = pd.read_csv(selected_path)
    for seed in range(5):
        if not np.array_equal(selected.loc[selected.seed.eq(seed), "panel_row"].to_numpy(), subsets[seed]):
            raise ValueError(f"MLP training subset differs for seed {seed}.")
    hashes = {str(p): sha256(p) for p in [config_path, rows_path, selected_path]}
    saved = {}
    for seed in range(5):
        folder = directory / f"wd_1e-05_seed{seed}"
        if not (folder / "done.json").is_file():
            raise ValueError(f"MLP fit is incomplete: {folder}")
        for step in [100, 3000]:
            path = folder / f"predictions_step{step:04d}.npz"
            with np.load(path, allow_pickle=False) as arrays:
                prediction = arrays["dev_predictions"].astype(np.float64)
            if prediction.shape != (len(dev),) or not np.isfinite(prediction).all():
                raise ValueError(f"Invalid saved MLP predictions: {path}")
            saved[seed, step] = prediction
            hashes[str(path)] = sha256(path)
    return saved, hashes


def summarize(output, results):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    table = pd.DataFrame(results)
    table.to_csv(output / "runs.csv", index=False)
    keys = ["MSE", "MAE", "IC", "prediction_mean", "prediction_sd", "train_MSE"]
    summary = table.groupby("comparison")[keys].agg(["mean", "std"])
    summary.columns = [f"{metric}_{stat}" for metric, stat in summary.columns]
    summary["n_records"] = table.groupby("comparison").size()
    summary.to_csv(output / "summary.csv")
    zero = float(table.loc[table.comparison.eq("zero"), "MSE"].iloc[0])
    controls = table[table.comparison.eq("mlp_step3000")].set_index("seed")
    pairs = []
    for alpha in [1, 100, 10000]:
        data = table[table.comparison.eq(f"ridge_alpha{alpha}")].set_index("seed")
        for seed in range(5):
            pairs.append({"alpha": alpha, "seed": seed,
                          "MSE_difference_vs_zero": float(data.loc[seed, "MSE"] - zero),
                          "MSE_difference_vs_MLP3000": float(data.loc[seed, "MSE"] - controls.loc[seed, "MSE"])})
    pd.DataFrame(pairs).to_csv(output / "paired_MSE_differences.csv", index=False)
    order = ["mlp_step100", "mlp_step3000", "ridge_alpha1", "ridge_alpha100", "ridge_alpha10000"]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), constrained_layout=True)
    for ax, metric, label in [(axes[0], "MSE", "D MSE (lower is better)"),
                              (axes[1], "prediction_sd", "D prediction SD (percentage points)")]:
        g = summary.loc[order]
        ax.errorbar(np.arange(len(order)), g[f"{metric}_mean"],
                    yerr=g[f"{metric}_std"].fillna(0), fmt="o", capsize=5)
        for i, name in enumerate(order):
            ax.scatter(np.full(5, i), table.loc[table.comparison.eq(name), metric], alpha=.4, s=15)
        ax.set_xticks(np.arange(len(order)), ["MLP\n100 steps", "MLP\n3000 steps", "Ridge\nalpha=1",
                                                    "Ridge\nalpha=100", "Ridge\nalpha=10000"])
        ax.axhline(zero if metric == "MSE" else 0, color="black", linestyle="--", label="Zero prediction")
        ax.set_ylabel(label); ax.grid(axis="y", alpha=.25); ax.legend(fontsize=8)
    fig.suptitle("Same-subset D (2018) diagnostics: five-subset mean +/- SD; exploratory")
    fig.savefig(output / "fig_ridge_vs_mlp.png", dpi=180)
    fig.savefig(output / "fig_ridge_vs_mlp.pdf")
    plt.close(fig)
    print(summary[["MSE_mean", "MSE_std", "MAE_mean", "IC_mean", "prediction_sd_mean"]].to_string())


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--repo-root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--mlp-dir", type=Path, required=True, help="Completed MLP learning-curve output directory.")
    parser.add_argument("--source-dir", type=Path, default=None, help="Original span-transfer development run.")
    parser.add_argument("--output-dir", type=Path, default=None, help="Must not already exist.")
    parser.add_argument("--validate-only", action="store_true", help="Check inputs without fitting models or creating outputs.")
    args = parser.parse_args()
    root = args.repo_root.expanduser().resolve()
    sys.path.insert(0, str(root / "src"))
    # Reuse existing integrity checks and B's load(), rather than rebuilding data.
    from diagnose_mlp_learning_curves import prepare, sha256, write_json
    source = (args.source_dir or root / "outputs/span_transfer/dev").expanduser().resolve()
    mlp_directory = args.mlp_dir.expanduser().resolve()
    shared, source_contract, df, X, y, pool, dev, subsets, source_hashes = prepare(root, source)
    mlp_predictions, mlp_hashes = load_mlp(mlp_directory, df, dev, subsets,
                                          source_contract["panel_sha256"], sha256)
    sectors = sorted(df.sector.unique())
    feature_names = list(shared.FEATURES) + [f"sector={name}" for name in sectors]
    if len(feature_names) != X.shape[1]:
        raise ValueError("Feature-name mapping differs from B's matrix.")
    print("Validated five saved subsets, B features/scaling, P/D rows and MLP sources.")
    print("Plan: 5 subsets x 3 Ridge alphas = 15 deterministic fits; D (2018) only.")
    if args.validate_only:
        print("Validation only: no models fitted and no output directory created.")
        return

    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
    output = (args.output_dir or root / "outputs/ridge_subset_diagnostic" / f"dev_{stamp}").expanduser().resolve()
    protected = [root / "src", root / "data", source, mlp_directory,
                 root / "outputs/span_transfer", root / "outputs/selection",
                 root / "outputs/interventions", root / "outputs/mlp_training_diagnostic"]
    if output == root or any(output == p or p in output.parents for p in protected):
        parser.error("Output must be outside original code, data and experiment directories.")
    if output.exists():
        parser.error("Output already exists; select a new directory.")
    output.mkdir(parents=True)
    contract = {"experiment": "same_subset_ridge_dev_diagnostic", "seeds": list(range(5)),
                "alphas": [1, 100, 10000], "solver": "cholesky", "fit_intercept": True,
                "dtype": "float64, using B's already-preprocessed float32 inputs/targets",
                "evaluation_role": "D", "evaluation_year": 2018,
                "mlp_checkpoints": [100, 3000], "mlp_weight_decay": 1e-5,
                "panel_sha256": source_contract["panel_sha256"],
                "B_source_sha256": source_contract["source_sha256"],
                "saved_input_sha256": source_hashes, "saved_mlp_sha256": mlp_hashes,
                "script_sha256": sha256(__file__),
                "validation_helper_sha256": sha256(root / "src/diagnose_mlp_learning_curves.py"),
                "sklearn_version": sklearn.__version__, "numpy_version": np.__version__,
                "automatic_alpha_selection": False, "threads": 1}
    write_json(output / "config.json", {"contract": contract, "created_at": stamp})
    print(f"Output: {output}", flush=True)
    pd.DataFrame({"panel_row": dev, "symbol": df.iloc[dev].symbol.to_numpy(),
                  "date": df.iloc[dev].date.to_numpy(), "y": df.iloc[dev].y.to_numpy()}).to_csv(output / "dev_rows.csv", index=False)
    pd.DataFrame({"seed": np.repeat(np.arange(5), 20000),
                  "panel_row": np.concatenate([subsets[s] for s in range(5)])}).to_csv(output / "selected_rows.csv", index=False)
    write_json(output / "feature_names.json", feature_names)
    results = [{"comparison": "zero", "seed": np.nan, "alpha": np.nan,
                "train_MSE": np.nan, **describe(shared, df, dev, np.zeros(len(dev)))}]
    xd = X[dev].astype(np.float64)
    with threadpool_limits(limits=1):
        for seed in range(5):
            for step in [100, 3000]:
                results.append({"comparison": f"mlp_step{step}", "seed": seed, "alpha": np.nan,
                                "train_MSE": np.nan,
                                **describe(shared, df, dev, mlp_predictions[seed, step])})
            selected = subsets[seed]
            xt, yt = X[selected].astype(np.float64), y[selected].astype(np.float64)
            for alpha in [1, 100, 10000]:
                started = time.perf_counter()
                model = Ridge(alpha=alpha, fit_intercept=True, solver="cholesky")
                model.fit(xt, yt)
                prediction = model.predict(xd)
                if not np.isfinite(prediction).all():
                    raise ValueError("Non-finite Ridge predictions.")
                row = {"comparison": f"ridge_alpha{alpha}", "seed": seed, "alpha": alpha,
                       "train_MSE": float(np.mean((model.predict(xt) - df.iloc[selected].y.to_numpy()) ** 2)),
                       "fit_and_predict_seconds": time.perf_counter() - started,
                       **describe(shared, df, dev, prediction)}
                results.append(row)
                np.savez_compressed(output / f"ridge_alpha{alpha}_seed{seed}.npz",
                                    selected_panel_rows=selected, dev_panel_rows=dev,
                                    dev_predictions=prediction, coefficients=model.coef_,
                                    intercept=np.asarray(model.intercept_))
                write_json(output / f"ridge_alpha{alpha}_seed{seed}.json", clean_json(row))
                print(f"Seed {seed}, alpha {alpha}: D-MSE={row['MSE']:.6f}, "
                      f"MAE={row['MAE']:.6f}, IC={row['IC']:.5f}", flush=True)
                pd.DataFrame(results).to_csv(output / "runs_partial.csv", index=False)
    summarize(output, results)
    print("Completed 15 Ridge fits; no MLP retraining, R/T evaluation or original-file changes.")
    print("Read summary.csv and fig_ridge_vs_mlp.png. Comparisons are exploratory.")


if __name__ == "__main__":
    main()
