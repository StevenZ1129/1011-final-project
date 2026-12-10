"""Diagnose B's MLP on saved all-P random subsets without changing old results.

Run from the repository root after copying this file into src/:
    python3 -I src/diagnose_mlp_learning_curves.py --validate-only
    python3 -I src/diagnose_mlp_learning_curves.py --smoke
    python3 -I src/diagnose_mlp_learning_curves.py

The full experiment contains ten fresh fits: seeds 0-4, each with Adam weight
decay 1e-5 and 1e-3. It imports B's MLP, CFG and load() directly. The explicit
training loop preserves B's initialization, Adam and batch sampling, and adds
observations after 0, 100, 300, 500, 1000, 2000 and 3000 updates. The saved
20,000-row subset is authoritative. Replaying its sampling operation advances
the NumPy generator to the same position as B's original train() function.

All diagnostics use the selected P subset and D (2018), never R or T. The full
selected-subset MSE is measured in evaluation mode, not estimated from the last
training batch. Step zero is an untrained model, not the zero-prediction baseline.
No early stopping or automatic configuration selection is performed. Development
curves, half-trained checkpoints and any configuration comparisons are exploratory.

Outputs go to a newly created, timestamped directory. --resume requires an explicit
--output-dir and an identical input/configuration contract; incomplete fits restart
from step zero, while verified completed fits are reused. No original files change.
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
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n",
                         encoding="utf-8")
    temporary.replace(path)


@torch.no_grad()
def predict(model, values, batch_size=16384):
    model.eval()
    output = np.concatenate([
        model(values[start:start + batch_size]).cpu().numpy()
        for start in range(0, len(values), batch_size)
    ])
    if not np.isfinite(output).all():
        raise ValueError("Non-finite predictions.")
    return output


def metrics(prediction, target):
    p = prediction.astype(np.float64)
    y = target.astype(np.float64)
    return {
        "MSE": float(np.mean((p - y) ** 2)),
        "MAE": float(np.mean(np.abs(p - y))),
        "prediction_mean": float(p.mean()),
        "prediction_sd": float(p.std(ddof=0)),
        "target_mean": float(y.mean()),
        "target_sd": float(y.std(ddof=0)),
        "zero_MSE": float(np.mean(y ** 2)),
    }


def prepare(root, source):
    sys.path.insert(0, str(root / "src"))
    import run_selection as shared

    contract = json.loads((source / "config.json").read_text())["contract"]
    if contract["smoke"] or contract["evaluation_role"] != "D":
        raise ValueError("Source must be the completed span-transfer development run.")
    if contract["samples"] != 20000 or contract["seeds"] != list(range(5)):
        raise ValueError("Expected 20,000 saved rows per seed and seeds 0-4.")
    if dict(shared.CFG) != contract["training_config"]:
        raise ValueError("B's configuration differs from the original run.")
    if shared.CFG["steps"] != 3000:
        raise ValueError("Expected B's 3,000-update configuration.")
    if sha256(shared.PANEL) != contract["panel_sha256"]:
        raise ValueError("Panel hash differs from the saved run.")
    for name, digest in contract["source_sha256"].items():
        if sha256(root / "src" / name) != digest:
            raise ValueError(f"Source hash changed: {name}")

    df, X, y = shared.load()
    pool = np.flatnonzero(df["role"].eq("P").to_numpy())
    dev = np.flatnonzero(df["role"].eq("D").to_numpy())
    if len(pool) != 509957 or len(dev) != 105392:
        raise ValueError("Unexpected P or D size.")
    if set(df.iloc[dev]["date"].dt.year) != {2018}:
        raise ValueError("Evaluation rows must belong to 2018 only.")
    used = np.concatenate([pool, dev])
    if not np.isfinite(X[used]).all() or not np.isfinite(y[used]).all():
        raise ValueError("Non-finite P/D features or labels.")
    if df.iloc[used].duplicated(["symbol", "date"]).any():
        raise ValueError("Duplicate P/D stock-day keys.")
    subsets, source_files = {}, {}
    for seed in range(5):
        path = source / "individual_runs" / f"all_P_random_seed{seed}.npz"
        result = path.with_suffix(".json")
        with np.load(path, allow_pickle=False) as arrays:
            selected = arrays["selected_panel_rows"].copy()
            saved_dev = arrays["dev_panel_rows"]
            saved_pred = arrays["dev_predictions"]
        if selected.ndim != 1 or not np.issubdtype(selected.dtype, np.integer):
            raise ValueError(f"Invalid subset indices for seed {seed}.")
        if len(selected) != 20000 or len(np.unique(selected)) != 20000:
            raise ValueError(f"Invalid subset size for seed {seed}.")
        expected = np.random.default_rng(seed).choice(pool, 20000, replace=False)
        if not np.array_equal(selected, expected) or not np.array_equal(saved_dev, dev):
            raise ValueError(f"Saved row ordering/sampling mismatch for seed {seed}.")
        if saved_pred.shape != (len(dev),) or not np.isfinite(saved_pred).all():
            raise ValueError(f"Invalid source predictions for seed {seed}.")
        saved = json.loads(result.read_text())
        original_mse = np.mean((saved_pred.astype(float) - df.iloc[dev]["y"].to_numpy()) ** 2)
        if not np.isclose(original_mse, saved["MSE"], rtol=1e-9, atol=1e-9):
            raise ValueError(f"Source metric mismatch for seed {seed}.")
        subsets[seed] = selected
        source_files[str(path)] = sha256(path)
        source_files[str(result)] = sha256(result)
    source_files[str(source / "config.json")] = sha256(source / "config.json")
    return shared, contract, df, X, y, pool, dev, subsets, source_files


def run_fit(shared, X, y, pool, dev, selected, seed, decay, steps, observations, folder,
            source, original_versions):
    folder.mkdir(exist_ok=True)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    replay = rng.choice(pool, len(selected), replace=False)
    if not np.array_equal(replay, selected):
        raise ValueError("Saved subset replay failed.")
    # Local indices retain the saved subset order and B's exact batch sequence.
    train_values = torch.from_numpy(X[selected])
    dev_values = torch.from_numpy(X[dev])
    targets = torch.from_numpy(y[selected])
    model = shared.MLP(X.shape[1])
    optimizer = torch.optim.Adam(model.parameters(), lr=shared.CFG["lr"],
                                 weight_decay=decay)
    records = []
    train_seconds = 0.0

    def observe(step):
        train_pred = predict(model, train_values)
        dev_pred = predict(model, dev_values)
        row = {"seed": seed, "weight_decay": decay, "step": step,
               "train_seconds": train_seconds}
        for split, pred, target in [("train", train_pred, y[selected]),
                                    ("dev", dev_pred, y[dev])]:
            row.update({f"{split}_{key}": value for key, value in metrics(pred, target).items()})
        row["generalization_gap"] = row["dev_MSE"] - row["train_MSE"]
        records.append(row)
        pd.DataFrame(records).to_csv(folder / "learning_curve.csv", index=False)
        np.savez_compressed(folder / f"predictions_step{step:04d}.npz",
                            train_predictions=train_pred, dev_predictions=dev_pred)
        torch.save({"step": step, "seed": seed, "weight_decay": decay,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "numpy_generator_state": rng.bit_generator.state,
                    "torch_rng_state": torch.get_rng_state()},
                   folder / f"checkpoint_step{step:04d}.pt")
        print(f"  step {step:4d}: train MSE={row['train_MSE']:.6f}, "
              f"dev MSE={row['dev_MSE']:.6f}, "
              f"dev prediction SD={row['dev_prediction_sd']:.4f}", flush=True)
        return dev_pred

    observe(0)
    interval_start = time.perf_counter()
    final_prediction = None
    for step in range(1, steps + 1):
        model.train()
        batch = rng.integers(0, len(selected), shared.CFG["batch"])
        loss = torch.nn.functional.mse_loss(model(train_values[batch]), targets[batch])
        if not torch.isfinite(loss):
            raise ValueError(f"Non-finite loss at step {step}.")
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        if step in observations:
            train_seconds += time.perf_counter() - interval_start
            final_prediction = observe(step)
            interval_start = time.perf_counter()

    comparison = None
    if decay == shared.CFG["weight_decay"] and steps == shared.CFG["steps"]:
        with np.load(source / "individual_runs" / f"all_P_random_seed{seed}.npz") as a:
            old = a["dev_predictions"]
        comparison = {"max_absolute_prediction_difference": float(np.max(np.abs(old - final_prediction))),
                      "prediction_allclose_rtol1e-4_atol1e-5": bool(np.allclose(old, final_prediction, rtol=1e-4, atol=1e-5)),
                      "old_dev_MSE": metrics(old, y[dev])["MSE"],
                      "new_dev_MSE": records[-1]["dev_MSE"],
                      "original_versions": original_versions,
                      "note": "Cross-version/platform numerical differences are possible; inspect before interpreting curves."}
        write_json(folder / "original_run_comparison.json", comparison)
        print(f"  Original prediction max difference: {comparison['max_absolute_prediction_difference']:.3g}",
              flush=True)
    artifacts = {p.name: sha256(p) for p in folder.iterdir() if p.is_file() and p.name != "done.json"}
    write_json(folder / "done.json", {"artifacts": artifacts, "original_comparison": comparison})
    return records


def summarize(output, records):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    runs = pd.DataFrame(records).sort_values(["weight_decay", "seed", "step"])
    runs.to_csv(output / "learning_curves.csv", index=False)
    columns = ["train_MSE", "dev_MSE", "generalization_gap", "dev_prediction_mean",
               "dev_prediction_sd", "train_prediction_mean", "train_prediction_sd"]
    summary = runs.groupby(["weight_decay", "step"])[columns].agg(["mean", "std"])
    summary.columns = [f"{key}_{stat}" for key, stat in summary.columns]
    summary.to_csv(output / "learning_curve_summary.csv")
    paired = runs[runs.weight_decay.eq(1e-3)].merge(
        runs[runs.weight_decay.eq(1e-5)], on=["seed", "step"], suffixes=("_strong", "_original"))
    paired["dev_MSE_delta_strong_minus_original"] = paired.dev_MSE_strong - paired.dev_MSE_original
    paired[["seed", "step", "dev_MSE_delta_strong_minus_original"]].to_csv(
        output / "paired_weight_decay_differences.csv", index=False)
    final = runs[runs.step.eq(runs.step.max())]
    final.to_csv(output / "final_checkpoint_metrics.csv", index=False)

    fig, axes = plt.subplots(2, 2, figsize=(12, 8), constrained_layout=True)
    for decay, color in [(1e-5, "tab:blue"), (1e-3, "tab:orange")]:
        data = runs[runs.weight_decay.eq(decay)]
        for ax, metric in zip(axes.flat, ["train_MSE", "dev_MSE", "dev_prediction_sd", "dev_prediction_mean"]):
            for _, seed_data in data.groupby("seed"):
                ax.plot(seed_data.step, seed_data[metric], color=color, alpha=.17, linewidth=.8)
            g = data.groupby("step")[metric].agg(["mean", "std"])
            xx = g.index.to_numpy(); yy = g["mean"].to_numpy(); sd = g["std"].fillna(0).to_numpy()
            ax.plot(xx, yy, marker="o", color=color, label=f"weight decay {decay:g}")
            ax.fill_between(xx, yy - sd, yy + sd, color=color, alpha=.13)
    axes[0, 0].axhline(runs.train_zero_MSE.mean(), color="black", linestyle="--",
                      label="Mean selected-subset zero MSE")
    axes[0, 1].axhline(runs.dev_zero_MSE.iloc[0], color="black", linestyle="--", label="D zero MSE")
    axes[1, 1].axhline(0, color="black", linestyle="--")
    for ax, title in zip(axes.flat, ["Selected training subset MSE", "D (2018) MSE",
                                    "D prediction standard deviation", "D prediction mean"]):
        ax.set(title=title, xlabel="Optimizer updates")
        ax.grid(alpha=.2); ax.legend(fontsize=8)
    fig.suptitle("Exploratory P/D diagnostics: mean +/- seed SD; step 0 is untrained")
    fig.savefig(output / "fig_learning_curves.png", dpi=180)
    fig.savefig(output / "fig_learning_curves.pdf")
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(9, 4), constrained_layout=True)
    for decay, data in runs.groupby("weight_decay"):
        g = data.groupby("step").generalization_gap.agg(["mean", "std"])
        xx = g.index.to_numpy(); yy = g["mean"].to_numpy(); sd = g["std"].fillna(0).to_numpy()
        ax.plot(xx, yy, marker="o", label=f"weight decay {decay:g}")
        ax.fill_between(xx, yy-sd, yy+sd, alpha=.15)
    ax.axhline(0, color="black", linestyle="--")
    ax.set(xlabel="Optimizer updates", ylabel="D MSE - selected training MSE",
           title="Generalization gap (descriptive; P and D have different distributions)")
    ax.grid(alpha=.2); ax.legend()
    fig.savefig(output / "fig_generalization_gap.png", dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--repo-root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--source-dir", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--validate-only", action="store_true", help="Validate all inputs; do not train or create output files.")
    parser.add_argument("--smoke", action="store_true", help="Two fits, seed 0, 20 updates; separate output directory.")
    parser.add_argument("--resume", action="store_true", help="Reuse verified completed fits in an explicitly specified output directory.")
    args = parser.parse_args()
    if args.threads < 1 or (args.resume and args.output_dir is None):
        parser.error("Threads must be positive; --resume requires --output-dir.")
    root = args.repo_root.expanduser().resolve()
    source = (args.source_dir or root / "outputs/span_transfer/dev").expanduser().resolve()
    shared, original, df, X, y, pool, dev, subsets, input_files = prepare(root, source)
    seeds = [0] if args.smoke else list(range(5))
    steps = 20 if args.smoke else 3000
    observations = [0, 10, 20] if args.smoke else [0, 100, 300, 500, 1000, 2000, 3000]
    print(f"Validated saved subsets, row ordering, panel and B source hashes. P={len(pool):,}; D={len(dev):,}.")
    print(f"Plan: {len(seeds) * 2} fits; weight decay 1e-5 / 1e-3; {steps} updates.")
    if args.validate_only:
        print("Validation only: no training and no output directory created.")
        return

    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
    tag = "smoke" if args.smoke else "dev"
    output = (args.output_dir or root / "outputs/mlp_training_diagnostic" / f"{tag}_{stamp}").expanduser().resolve()
    protected = [source, root / "src", root / "data", root / "outputs/span_transfer",
                 root / "outputs/selection", root / "outputs/interventions"]
    if output == root or any(output == p or p in output.parents for p in protected):
        parser.error("Output must not be inside original code, data or experiment directories.")
    contract = {"experiment": "mlp_learning_curve_diagnostic", "smoke": args.smoke,
                "repo_root": str(root), "source_dir": str(source), "seeds": seeds,
                "weight_decays": [1e-5, 1e-3], "steps": steps, "observations": observations,
                "batch": shared.CFG["batch"], "lr": shared.CFG["lr"],
                "threads": args.threads, "script_sha256": sha256(__file__),
                "panel_sha256": original["panel_sha256"], "source_sha256": original["source_sha256"],
                "saved_input_sha256": input_files, "evaluation_role": "D", "evaluation_year": 2018,
                "versions": {"python": platform.python_version(), "numpy": np.__version__,
                             "pandas": pd.__version__, "torch": str(torch.__version__)}}
    if args.resume:
        existing = json.loads((output / "config.json").read_text())
        if existing["contract"] != contract:
            parser.error("Resume contract differs; select a fresh output directory.")
    else:
        if output.exists():
            parser.error("Output directory already exists. Use a fresh directory or --resume.")
        output.mkdir(parents=True)
        write_json(output / "config.json", {"contract": contract, "created_at": stamp})
    print(f"Output: {output}", flush=True)
    torch.set_num_threads(args.threads)
    pd.DataFrame({"panel_row": dev, "symbol": df.iloc[dev].symbol.to_numpy(),
                  "date": df.iloc[dev].date.to_numpy(), "y": y[dev]}).to_csv(output / "dev_rows.csv", index=False)
    pd.DataFrame({"seed": np.repeat(seeds, 20000),
                  "panel_row": np.concatenate([subsets[s] for s in seeds])}).to_csv(output / "selected_rows.csv", index=False)
    records = []
    for seed in seeds:
        for decay in [1e-5, 1e-3]:
            folder = output / f"wd_{decay:g}_seed{seed}"
            done = folder / "done.json"
            print(f"Seed {seed}, weight decay {decay:g}", flush=True)
            if done.exists():
                completion = json.loads(done.read_text())
                for name, digest in completion["artifacts"].items():
                    if sha256(folder / name) != digest:
                        raise ValueError(f"Completed output changed or missing: {folder / name}")
                saved = pd.read_csv(folder / "learning_curve.csv")
                if saved.step.tolist() != observations:
                    raise ValueError("Incomplete saved curve.")
                records.extend(saved.to_dict("records"))
                print("  Reused verified completed fit.", flush=True)
            else:
                records.extend(run_fit(shared, X, y, pool, dev, subsets[seed], seed, decay,
                                       steps, set(observations), folder, source, original["versions"]))
    summarize(output, records)
    print(f"Completed {len(seeds) * 2} fits. No R/T evaluation or old-result changes.")
    print("Review learning_curve_summary.csv and fig_learning_curves.png.")
    print("Original-weight-decay final predictions are compared with saved source predictions.")


if __name__ == "__main__":
    main()
