"""MovieLens 1M: rank each user's movies with CatBoost (YetiRank) and compare with baselines.

  1. per-user time split: oldest 70 % train, next 10 % validation (early stopping), newest 20 % test;
  2. features from training ratings only (movie / user averages, user-genre affinity, genres, year);
  3. score the test set once with NDCG@10 per user, against popularity and average-rating baselines.

Needs data/ml-1m/ (download from https://grouplens.org/datasets/movielens/1m/, not redistributable).

Run:  python train_ranking.py [--users N] [--out DIR]
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from catboost import CatBoostRanker, Pool

from src import config, data, plots
from src.ranking import CAT_FEATURES, FEATURES, build_features, mean_ndcg, temporal_split


def pool(df):
    return Pool(df[FEATURES], label=df["relevance"], group_id=df["userId"], cat_features=CAT_FEATURES)


def main(n_users: int, out_dir: Path):
    t0 = time.time()
    out_dir.mkdir(parents=True, exist_ok=True)
    plots.set_style()

    ratings, users, movies = data.load_movielens()
    if n_users and n_users < ratings["userId"].nunique():
        keep = pd.Series(ratings["userId"].unique()).sample(n_users, random_state=config.SEED)
        ratings = ratings[ratings["userId"].isin(keep)]
    df = build_features(temporal_split(ratings), users, movies)
    tr, va, te = (df[df["part"] == p] for p in ("train", "val", "test"))
    print(f"Users {df['userId'].nunique():,} | train {len(tr):,} / val {len(va):,} / test {len(te):,} ratings")

    results, params = {}, {}
    te = te.assign(random=np.random.RandomState(config.SEED).rand(len(te)),
                   popularity=te["movie_count_log"], movie_average=te["movie_mean"],
                   user_genre_affinity=te["user_genre_mean"])
    for b in ["random", "popularity", "movie_average", "user_genre_affinity"]:
        results[f"Baseline: {b.replace('_', ' ')}"] = mean_ndcg(te, b)

    best_val, best_model = -1, None
    for depth, lr in [(6, 0.1), (8, 0.05)]:
        t = time.time()
        m = CatBoostRanker(loss_function="YetiRank", eval_metric="NDCG:top=10", iterations=1500, depth=depth,
                           learning_rate=lr, random_seed=config.SEED, od_type="Iter", od_wait=100, verbose=0,
                           thread_count=-1)
        m.fit(pool(tr), eval_set=pool(va), use_best_model=True)
        val = mean_ndcg(va.assign(s=m.predict(va[FEATURES])), "s")  # same metric as the test set
        print(f"  depth {depth}, lr {lr}: validation NDCG@10 {val:.4f}, {m.get_best_iteration()} trees "
              f"({time.time() - t:.0f}s)")
        if val > best_val:
            best_val, best_model = val, m
            params = {"depth": depth, "learning_rate": lr, "trees": m.get_best_iteration()}

    te = te.assign(catboost=best_model.predict(te[FEATURES]))
    results["CatBoost ranker (YetiRank)"] = mean_ndcg(te, "catboost")
    table = pd.Series(results, name="ndcg@10")
    print("\nTest NDCG@10 (per-user, averaged):\n", table.round(4).to_string())

    imp = pd.Series(best_model.get_feature_importance(pool(va)), index=FEATURES).sort_values(ascending=False)
    plots.bar_comparison(table, out_dir, "ranking_ndcg_comparison.png", "MovieLens: test NDCG@10 per user",
                         "NDCG@10", highlight=["CatBoost"])
    plots.importance(imp.head(12), out_dir, "ranking_feature_importance.png", "CatBoost ranker: feature importance",
                     "importance")

    metrics = {"users": int(df["userId"].nunique()),
               "rows": {"train": len(tr), "val": len(va), "test": len(te)},
               "best_params": params, "validation_ndcg@10": best_val, "test_ndcg@10": table.round(4).to_dict(),
               "feature_importance": imp.round(3).to_dict(), "runtime_s": round(time.time() - t0)}
    (out_dir / "ranking_metrics.json").write_text(json.dumps(metrics, indent=2, default=str))
    print(f"\nWritten to {out_dir} ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--users", type=int, default=0, help="random sample of users (0 = all 6,040)")
    ap.add_argument("--out", type=Path, default=config.OUTPUT_DIR)
    args = ap.parse_args()
    main(args.users, args.out)
