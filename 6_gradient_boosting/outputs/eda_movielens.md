# MovieLens 1M: exploratory data analysis

## Structure
- 1,000,209 ratings from 6,040 users on 3,706 movies (3,883 in the catalogue).
- Matrix density 4.5%: most user-movie pairs are unrated.
- Ratings from 2000-04-25 to 2003-02-28; every user rated at least 20 movies (median 96, max 2,314).

![](eda_movielens.png)

## Ratings
Share of each rating (%):

|   rating |   share_% |
|---------:|----------:|
|        1 |       5.6 |
|        2 |      10.8 |
|        3 |      26.1 |
|        4 |      34.9 |
|        5 |      22.6 |

- Mean 3.58, median 4: users mostly rate movies they liked. Relevance for ranking: 1-2 -> 0, 3 -> 1, 4 -> 2, 5 -> 3.

## Popularity bias
- The top 10 % of movies receive 44% of all ratings; 290 movies have fewer than 5 ratings.
- Averages of rarely rated movies are noisy, so movie means are shrunk towards the global mean; a popularity baseline is included because it is hard to beat.

## Notes that shape the model
- Split per user by time (oldest 70 % train, next 10 % validation, newest 20 % test): the model predicts a user's future taste from their past.
- `rating` is the label, so it can never be a feature; user and movie statistics are computed from training ratings only (leave-one-out for training rows).
- `zip` is dropped: it is close to personally identifying and adds noise.
