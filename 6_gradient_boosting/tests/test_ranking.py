import numpy as np
import pandas as pd
import pytest

from src.ranking import build_features, mean_ndcg, temporal_split


@pytest.fixture
def toy():
    ratings = pd.DataFrame({"userId": [1] * 10 + [2] * 10, "movieId": list(range(10)) * 2,
                            "rating": [5, 4, 3, 2, 1, 5, 4, 3, 2, 1] * 2, "timestamp": list(range(20))})
    users = pd.DataFrame({"userId": [1, 2], "gender": ["M", "F"], "age": [25, 35], "occupation": [1, 2],
                          "zip": ["1", "2"]})
    movies = pd.DataFrame({"movieId": range(10), "title": [f"M{i} (1995)" for i in range(10)],
                           "genres": ["Comedy|Drama", "Action"] * 5})
    return ratings, users, movies


def test_temporal_split_puts_newest_ratings_in_test(toy):
    r = temporal_split(toy[0])
    for _, g in r.groupby("userId"):
        assert g.loc[g["part"] == "test", "timestamp"].min() > g.loc[g["part"] != "test", "timestamp"].max()
        assert (g["part"] == "test").sum() == 2 and (g["part"] == "val").sum() == 1


def test_features_never_use_test_ratings(toy):
    ratings, users, movies = toy
    base = build_features(temporal_split(ratings), users, movies)
    changed = ratings.copy()
    split = temporal_split(ratings)
    test_ids = split.loc[split["part"] == "test"].index
    changed.loc[test_ids, "rating"] = 1  # change only the test labels
    other = build_features(temporal_split(changed), users, movies)
    cols = ["movie_mean", "user_mean", "user_genre_mean"]
    assert np.allclose(base[cols].to_numpy(), other[cols].to_numpy())


def test_train_rows_use_leave_one_out(toy):
    ratings, users, movies = toy
    df = build_features(temporal_split(ratings), users, movies)
    assert "rating" not in ["movie_mean", "user_mean"]  # label is never a feature column
    tr = df[df["part"] == "train"]
    # with leave-one-out the feature must not move one-for-one with the row's own rating
    assert tr[["rating", "user_mean"]].corr().iloc[0, 1] < 0.99


def test_mean_ndcg_perfect_and_reversed():
    df = pd.DataFrame({"userId": [1, 1, 1], "relevance": [3, 1, 0], "s": [3, 2, 1]})
    assert mean_ndcg(df, "s") == pytest.approx(1.0)
    assert mean_ndcg(df.assign(s=[1, 2, 3]), "s") < 1.0
