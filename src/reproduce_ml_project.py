"""
Reproduce the old ML project ("Predicting Short-Term Stock Returns Using Classical
ML Models") on FNSPID prices instead of Kaggle NYSE.

Same universe (S&P 500 as of end-2016, from Wikipedia = Kaggle securities.csv),
same years, features, splits, models, hyper-parameters and analyses as
ml_final_project.py:
  train 2010-2014, validation 2015, test 2016
  Random Walk, Sector Mean Return 5/10/20d, Linear, Ridge(alpha=1),
  Decision Tree(depth 5, leaf 100), Random Forest(100 trees, depth 5, leaf 100,
  max_samples 0.3), Gradient Boosting(100 stages, lr 0.05, depth 3, leaf 100)
  + sample-complexity, volume-group, tree-depth and feature-importance analyses.

Usage:
  python src/reproduce_ml_project.py            # writes outputs/reproduction/
"""

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # works under python -I

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.tree import DecisionTreeRegressor

from price_features import (NUMERIC_FEATURES, ROOT, SECURITIES, TARGET,
                            build_features, load_prices)

# Test-set numbers reported in the old paper (Table 1), Kaggle NYSE 2016.
OLD_TABLE1 = {
    "Random Walk": (0.020630, -0.000905),
    "Linear Regression": (0.020620, 0.000036),
    "Ridge Regression": (0.020620, 0.000036),
    "Decision Tree": (0.020690, -0.006732),
    "Gradient Boosting": (0.020700, -0.007788),
    "Random Forest": (0.020700, -0.007740),
    "Sector Mean Return 20d": (0.020774, -0.014981),
    "Sector Mean Return 10d": (0.020964, -0.033654),
    "Sector Mean Return 5d": (0.021288, -0.065805),
}


def split(df, start, end):
    return df[(df["date"] >= start) & (df["date"] < end)].copy()


class Design:
    """Standardise numeric features with training statistics + sector dummies."""

    def __init__(self, train_df):
        self.mean = train_df[NUMERIC_FEATURES].mean()
        self.std = train_df[NUMERIC_FEATURES].std(ddof=0).replace(0, 1)
        self.columns = None
        self.columns = self(train_df).columns

    def __call__(self, data):
        x = pd.concat([(data[NUMERIC_FEATURES] - self.mean) / self.std,
                       pd.get_dummies(data["sector"], prefix="sector")], axis=1)
        return x if self.columns is None else x.reindex(columns=self.columns, fill_value=0)


def evaluate(name, data, pred):
    y = data[TARGET].to_numpy()
    close, next_close = data["close"].to_numpy(), data["target_close_next_1d"].to_numpy()
    pred_close = close * (1 + pred)
    return {
        "model": name,
        "return_RMSE": np.sqrt(mean_squared_error(y, pred)),
        "return_MAE": mean_absolute_error(y, pred),
        "return_R2": r2_score(y, pred),
        "price_RMSE": np.sqrt(mean_squared_error(next_close, pred_close)),
        "price_MAE": mean_absolute_error(next_close, pred_close),
        "price_R2": r2_score(next_close, pred_close),
        # sign(0) never matches, so this is 0 for Random Walk by construction
        "direction_accuracy": np.mean(np.sign(y) == np.sign(pred)),
    }


def make_models():
    return {
        "Linear Regression": LinearRegression(),
        "Ridge Regression": Ridge(alpha=1.0),
        "Decision Tree": DecisionTreeRegressor(max_depth=5, min_samples_leaf=100,
                                               random_state=42),
        "Random Forest": RandomForestRegressor(n_estimators=100, max_depth=5,
                                               min_samples_leaf=100, max_samples=0.3,
                                               random_state=42, n_jobs=-1),
        "Gradient Boosting": GradientBoostingRegressor(n_estimators=100, learning_rate=0.05,
                                                       max_depth=3, min_samples_leaf=100,
                                                       random_state=42),
    }


def barh(series, title, xlabel, path):
    s = series.head(10)[::-1]
    plt.figure(figsize=(10, 6))
    plt.barh(s.index, s.values)
    plt.xlabel(xlabel)
    plt.title(title)
    plt.grid(axis="x", alpha=0.3)
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(ROOT, "outputs", "reproduction"))
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    out = lambda f: os.path.join(args.out, f)
    pd.set_option("display.width", 200, "display.max_columns", 20)

    # ---------------------------------------------------------------- data
    tickers = pd.read_csv(SECURITIES)["symbol"].tolist()
    prices, missing = load_prices(tickers, "2010-01-01", "2016-12-31")
    print(f"Universe: {len(tickers)} tickers in the end-2016 S&P 500 list; "
          f"{len(tickers) - len(missing)} have FNSPID prices, {len(missing)} missing")
    with open(out("missing_tickers.txt"), "w") as f:
        f.write("\n".join(missing) + "\n")

    model_df = build_features(prices)
    print(f"Clean rows: {len(model_df):,}  ({model_df['date'].min().date()} .. "
          f"{model_df['date'].max().date()}), symbols: {model_df['symbol'].nunique()}")

    train_df = split(model_df, "2010-01-01", "2015-01-01")
    val_df = split(model_df, "2015-01-01", "2016-01-01")
    test_df = split(model_df, "2016-01-01", "2017-01-01")
    print(f"train {len(train_df):,}  val {len(val_df):,}  test {len(test_df):,}")

    design = Design(train_df)
    X_train, X_val, X_test = design(train_df), design(val_df), design(test_df)
    y_train = train_df[TARGET]

    # ------------------------------------------------------- 1. main comparison
    models = make_models()
    preds_val, preds_test = {}, {}
    for name, m in models.items():
        print(f"fitting {name} ...", flush=True)
        m.fit(X_train, y_train)
        preds_val[name], preds_test[name] = m.predict(X_val), m.predict(X_test)

    def baselines(d):
        return {"Random Walk": np.zeros(len(d)),
                **{f"Sector Mean Return {w}d": d[f"sector_mean_return_{w}d"].to_numpy()
                   for w in (5, 10, 20)}}

    val_res = pd.DataFrame([evaluate(n, val_df, p) for n, p in
                            {**baselines(val_df), **preds_val}.items()])
    test_res = pd.DataFrame([evaluate(n, test_df, p) for n, p in
                             {**baselines(test_df), **preds_test}.items()])
    rw = test_res.set_index("model").loc["Random Walk", "price_RMSE"]
    test_res["price_RMSE_improvement_vs_RW"] = (rw - test_res["price_RMSE"]) / rw
    old = pd.DataFrame(OLD_TABLE1, index=["old_return_RMSE", "old_return_R2"]).T
    test_res = test_res.join(old, on="model")
    val_res.to_csv(out("table1_validation.csv"), index=False)
    test_res.to_csv(out("table1_test.csv"), index=False)
    print("\nValidation (2015)")
    print(val_res.sort_values("return_RMSE").to_string(index=False))
    print("\nTest (2016), with old Kaggle-NYSE numbers for comparison")
    print(test_res.sort_values("return_RMSE")[
        ["model", "return_RMSE", "old_return_RMSE", "return_R2", "old_return_R2",
         "price_RMSE", "direction_accuracy"]].to_string(index=False))

    # ------------------------------------------------- 2. sample complexity (Ridge)
    rows = []
    for end_year in range(2010, 2015):
        tr = model_df[model_df["date"].dt.year.between(2010, end_year)]
        d = Design(tr)
        m = Ridge(alpha=1.0).fit(d(tr), tr[TARGET])
        r = evaluate(f"Ridge 2010-{end_year}", test_df, m.predict(d(test_df)))
        r.update(train_end_year=end_year, num_training_rows=len(tr))
        rows.append(r)
    sc = pd.DataFrame(rows)
    sc.to_csv(out("table2_sample_complexity.csv"), index=False)
    print("\nSample complexity (Ridge, test 2016)")
    print(sc[["train_end_year", "num_training_rows", "return_RMSE", "return_R2",
              "price_RMSE", "price_R2"]].to_string(index=False))

    # ------------------------------------------------------ 3. volume groups
    vol = train_df.groupby("symbol")["volume"].mean().rename("avg_train_volume")
    tv = test_df.merge(vol, on="symbol", how="left")
    tv["volume_group"] = pd.qcut(tv["avg_train_volume"], q=3,
                                 labels=["Low Volume", "Medium Volume", "High Volume"])
    tv["ridge_pred"] = models["Ridge Regression"].predict(design(tv))
    rows = []
    for grp in ["Low Volume", "Medium Volume", "High Volume"]:
        gdf = tv[tv["volume_group"] == grp]
        rows.append(evaluate(f"Ridge - {grp}", gdf, gdf["ridge_pred"].to_numpy()))
        rows.append(evaluate(f"Random Walk - {grp}", gdf, np.zeros(len(gdf))))
    vr = pd.DataFrame(rows)
    vr.to_csv(out("table3_volume_groups.csv"), index=False)
    print("\nVolume groups (test 2016)")
    print(vr[["model", "return_RMSE", "return_R2", "price_RMSE", "price_R2"]]
          .to_string(index=False))

    vr["model_type"] = np.where(vr["model"].str.startswith("Ridge"), "Ridge", "Random Walk")
    vr["group"] = vr["model"].str.extract(r"(Low Volume|Medium Volume|High Volume)")[0]
    plt.figure(figsize=(7, 5))
    for mt in ["Random Walk", "Ridge"]:
        t = vr[vr["model_type"] == mt]
        plt.plot(t["group"], t["return_RMSE"], marker="o", label=mt)
    plt.xlabel("Volume Group"); plt.ylabel("Test Return RMSE")
    plt.title("Ridge vs Random Walk by Stock Volume Group"); plt.legend()
    plt.tight_layout(); plt.savefig(out("fig3_volume_groups.png"), dpi=150); plt.close()

    # -------------------------------------------------------- 4. tree depth
    rows = []
    for depth in [1, 2, 3, 5, 8, 12, 20]:
        t = DecisionTreeRegressor(max_depth=depth, min_samples_leaf=100,
                                  random_state=42).fit(X_train, y_train)
        row = {"max_depth": depth}
        for nm, X, d in [("train", X_train, train_df), ("val", X_val, val_df),
                         ("test", X_test, test_df)]:
            p = t.predict(X)
            row[f"{nm}_return_RMSE"] = np.sqrt(mean_squared_error(d[TARGET], p))
            row[f"{nm}_return_R2"] = r2_score(d[TARGET], p)
        rows.append(row)
    tc = pd.DataFrame(rows)
    tc["overfitting_gap"] = tc["val_return_RMSE"] - tc["train_return_RMSE"]
    tc.to_csv(out("tree_depth_complexity.csv"), index=False)
    print("\nDecision-tree depth")
    print(tc.to_string(index=False))
    plt.figure(figsize=(8, 5))
    for nm in ["train", "val", "test"]:
        plt.plot(tc["max_depth"], tc[f"{nm}_return_RMSE"], marker="o",
                 label=f"{nm.capitalize()} RMSE")
    plt.xlabel("Decision Tree Max Depth"); plt.ylabel("Return RMSE")
    plt.title("Decision Tree Complexity Analysis"); plt.legend(); plt.grid(True)
    plt.tight_layout(); plt.savefig(out("fig1_tree_depth.png"), dpi=150); plt.close()

    # ------------------------------------------- 5. coefficients / importances
    coef = pd.Series(models["Ridge Regression"].coef_, index=X_train.columns)
    coef = coef.reindex(coef.abs().sort_values(ascending=False).index)
    coef.rename("coefficient").to_csv(out("ridge_coefficients.csv"))
    barh(coef, "Ridge Regression Feature Coefficients", "Ridge Coefficient",
         out("fig2_ridge_coefficients.png"))
    imps = {}
    for name, fname in [("Decision Tree", "fig4_dt_importance.png"),
                        ("Random Forest", "fig5_rf_importance.png"),
                        ("Gradient Boosting", "fig6_gb_importance.png")]:
        imp = pd.Series(models[name].feature_importances_, index=X_train.columns) \
            .sort_values(ascending=False)
        imps[name] = imp
        barh(imp, f"{name} Feature Importance", "Feature Importance", out(fname))
    imp_df = pd.DataFrame(imps)
    imp_df.to_csv(out("tree_feature_importances.csv"))
    print("\nTop-5 tree importances")
    print(imp_df.sort_values("Random Forest", ascending=False).head(5).to_string())

    print(f"\nAll outputs in {os.path.abspath(args.out)}")


if __name__ == "__main__":
    main()
