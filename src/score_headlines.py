"""
Score every unique headline with
  L1  Loughran-McDonald (2025 master dictionary) word counts
  L2  FinBERT (ProsusAI/finbert) class probabilities

Input : data/interim/news_headlines.parquet   (from build_news_table.py)
Output: data/interim/headline_scores.parquet  keyed by title_norm

FinBERT runs on Apple MPS / CUDA when available, in shards of 50k titles that are
written to data/interim/finbert_shards/ so an interrupted run resumes where it
stopped.

  .venv/bin/python src/score_headlines.py            # both
  .venv/bin/python src/score_headlines.py --skip-finbert
"""

import argparse
import glob
import os
import re
import time

import numpy as np
import pandas as pd

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
INTERIM = os.path.join(ROOT, "data", "interim")
LM_PATH = os.path.join(ROOT, "data", "ref", "LM_MasterDictionary_1993-2025.csv")
LM_CATS = ["Negative", "Positive", "Uncertainty", "Litigious", "Constraining"]
WORD = re.compile(r"[A-Za-z]+")


def lm_scores(titles):
    lm = pd.read_csv(LM_PATH, usecols=["Word"] + LM_CATS, keep_default_na=False)
    sets = {c: set(lm.loc[lm[c] != 0, "Word"].str.upper()) for c in LM_CATS}
    rows = []
    for t in titles:
        words = [w.upper() for w in WORD.findall(t)]
        row = {f"lm_{c.lower()}": sum(w in sets[c] for w in words) for c in LM_CATS}
        row["lm_n_words"] = len(words)
        rows.append(row)
    out = pd.DataFrame(rows)
    pn = out["lm_positive"] + out["lm_negative"]
    out["lm_tone"] = np.where(pn > 0, (out["lm_positive"] - out["lm_negative"]) / pn.clip(lower=1), 0.0)
    return out


def finbert_scores(titles, batch_size, shard_size, shard_dir):
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    device = ("mps" if torch.backends.mps.is_available()
              else "cuda" if torch.cuda.is_available() else "cpu")
    tok = AutoTokenizer.from_pretrained("ProsusAI/finbert")
    model = AutoModelForSequenceClassification.from_pretrained("ProsusAI/finbert").to(device).eval()
    labels = [model.config.id2label[i].lower() for i in range(model.config.num_labels)]
    os.makedirs(shard_dir, exist_ok=True)
    print(f"FinBERT on {device}, labels {labels}, {len(titles):,} titles")

    n_shards = int(np.ceil(len(titles) / shard_size))
    t0 = time.time()
    for s in range(n_shards):
        path = os.path.join(shard_dir, f"shard_{s:04d}.parquet")
        if os.path.exists(path):
            continue
        chunk = titles[s * shard_size:(s + 1) * shard_size]
        order = np.argsort([len(t) for t in chunk])        # length-sorted batches
        probs = np.zeros((len(chunk), len(labels)), dtype=np.float32)
        with torch.inference_mode():
            for i in range(0, len(chunk), batch_size):
                idx = order[i:i + batch_size]
                enc = tok([chunk[j] for j in idx], padding=True, truncation=True,
                          max_length=64, return_tensors="pt").to(device)
                probs[idx] = torch.softmax(model(**enc).logits, -1).float().cpu().numpy()
        pd.DataFrame(probs, columns=[f"fb_{l}" for l in labels]).to_parquet(path)
        done = (s + 1) * shard_size
        rate = min(done, len(titles)) / (time.time() - t0)
        print(f"  shard {s + 1}/{n_shards}  {rate:,.0f} titles/s", flush=True)
    return pd.concat([pd.read_parquet(p) for p in
                      sorted(glob.glob(os.path.join(shard_dir, "shard_*.parquet")))],
                     ignore_index=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-finbert", action="store_true")
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--shard-size", type=int, default=50_000)
    args = ap.parse_args()

    news = pd.read_parquet(os.path.join(INTERIM, "news_headlines.parquet"),
                           columns=["title", "title_norm"])
    uniq = news.drop_duplicates("title_norm").reset_index(drop=True)
    titles = uniq["title"].tolist()
    print(f"{len(titles):,} unique headlines")

    scores = pd.concat([uniq[["title_norm"]], lm_scores(titles)], axis=1)
    print("LM done:", scores[["lm_positive", "lm_negative"]].gt(0).mean().round(3).to_dict())

    if not args.skip_finbert:
        fb = finbert_scores(titles, args.batch_size, args.shard_size,
                            os.path.join(INTERIM, "finbert_shards"))
        assert len(fb) == len(scores)
        scores = pd.concat([scores, fb], axis=1)
        scores["fb_net"] = scores["fb_positive"] - scores["fb_negative"]
        print("FinBERT argmax share:",
              scores[["fb_positive", "fb_negative", "fb_neutral"]].idxmax(axis=1)
              .value_counts(normalize=True).round(3).to_dict())

    scores.to_parquet(os.path.join(INTERIM, "headline_scores.parquet"), index=False)
    print("saved headline_scores.parquet")


if __name__ == "__main__":
    main()
