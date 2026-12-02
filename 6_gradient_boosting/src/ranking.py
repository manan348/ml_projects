"""MovieLens learning-to-rank: time-based split per user, features from training ratings only,
and NDCG@k evaluated per user.

The original notebook kept the `rating` column as a feature (the label is just the rating
re-coded) and computed user / movie averages on all ratings including the test ones, which is
why it reported NDCG = 1.0.
"""

import numpy as np
import pandas as pd
from sklearn.metrics import ndcg_score

from . import config

GENRES = ["Action", "Adventure", "Animation", "Children's", "Comedy", "Crime", "Documentary", "Drama", "Fantasy",
          "Film-Noir", "Horror", "Musical", "Mystery", "Romance", "Sci-Fi", "Thriller", "War", "Western"]
PRIOR = 20  # pseudo-ratings used to shrink averages of rarely rated movies towards the global mean


def temporal_split(ratings: pd.DataFrame, test_frac=0.2, val_frac=0.1):
    """For every user: oldest ratings -> train, next `val_frac` -> validation, newest `test_frac` -> test.
    This mimics predicting a user's future taste from their past."""
    r = ratings.sort_values(["userId", "timestamp"]).copy()
    pos = r.groupby("userId").cumcount()
    n = r.groupby("userId")["rating"].transform("size")
    n_test = (n * test_frac).round().astype(int)  # whole-number cut-offs avoid float rounding at the edges
    n_val = (n * val_frac).round().astype(int)
    r["part"] = np.where(pos >= n - n_test, "test", np.where(pos >= n - n_test - n_val, "val", "train"))
    return r


def _genre_matrix(movies):
    g = movies["genres"].str.get_dummies(sep="|").reindex(columns=GENRES, fill_value=0)
    return pd.concat([movies[["movieId"]], g], axis=1)


def build_features(r: pd.DataFrame, users, movies) -> pd.DataFrame:
    """Add features computed from TRAIN ratings only. Train rows use leave-one-out statistics so a
    row's own rating never feeds its features."""
    r = r.reset_index(drop=True).copy()
    train = r[r["part"] == "train"]
    is_tr = (r["part"] == "train").to_numpy()
    mu = train["rating"].mean()
    rating_tr = np.where(is_tr, r["rating"], 0.0)

    def loo_mean(key, prefix):
        s = train.groupby(key)["rating"].agg(["sum", "count"])
        m = r[[key]].join(s, on=key)
        tot, cnt = m["sum"].fillna(0) - rating_tr, m["count"].fillna(0) - is_tr
        r[f"{prefix}_mean"] = ((tot + PRIOR * mu) / (cnt + PRIOR)).to_numpy()
        r[f"{prefix}_count_log"] = np.log1p(cnt).to_numpy()

    loo_mean("movieId", "movie")
    loo_mean("userId", "user")

    # user-genre affinity: the user's (leave-one-out) average rating on the movie's genres
    gm = _genre_matrix(movies).set_index("movieId")
    tr_g = train[["userId", "movieId", "rating"]].join(gm, on="movieId")
    sums = {g: tr_g.loc[tr_g[g] == 1].groupby("userId")["rating"].agg(["sum", "count"]) for g in GENRES}
    rg = r[["userId", "movieId"]].join(gm, on="movieId")
    num = np.zeros(len(r))
    den = np.zeros(len(r))
    for g in GENRES:
        has = rg[g].to_numpy() == 1
        st = rg[["userId"]].join(sums[g], on="userId")
        s_ = st["sum"].fillna(0).to_numpy() - np.where(has, rating_tr, 0)
        c_ = st["count"].fillna(0).to_numpy() - np.where(has, is_tr, 0)
        num += np.where(has, s_, 0)
        den += np.where(has, c_, 0)
    r["user_genre_mean"] = np.where(den > 0, (num + 5 * r["user_mean"]) / (den + 5), r["user_mean"])
    r["user_genre_minus_user"] = r["user_genre_mean"] - r["user_mean"]

    movies = movies.assign(year=movies["title"].str.extract(r"\((\d{4})\)\s*$", expand=False).astype(float))
    r = r.merge(movies[["movieId", "year"]].join(_genre_matrix(movies).set_index("movieId"), on="movieId"),
                on="movieId", how="left")
    r = r.merge(users[["userId", "gender", "age", "occupation"]], on="userId", how="left")
    r["gender"] = (r["gender"] == "M").astype(int)
    r["rated_year"] = pd.to_datetime(r["timestamp"], unit="s").dt.year
    r["movie_age_when_rated"] = r["rated_year"] - r["year"]
    r["relevance"] = r["rating"].map(config.RATING_TO_RELEVANCE)
    return r.sort_values(["userId", "timestamp"]).reset_index(drop=True)


FEATURES = (["movie_mean", "movie_count_log", "user_mean", "user_count_log", "user_genre_mean",
             "user_genre_minus_user", "year", "movie_age_when_rated", "gender", "age", "occupation"] + GENRES)
CAT_FEATURES = ["occupation"]


def mean_ndcg(df: pd.DataFrame, score_col: str, k=10) -> float:
    """Average NDCG@k over users, ranking each user's test movies by `score_col`."""
    vals = []
    for _, g in df.groupby("userId"):
        if len(g) < 2:
            continue
        vals.append(ndcg_score([g["relevance"].to_numpy()], [g[score_col].to_numpy()], k=k))
    return float(np.mean(vals))
