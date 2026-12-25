# Movie recommendation with vectors

**English** · [Português](README.pt-BR.md)

How well can you recommend movies similar to a chosen one using only its content: overview, genres, keywords, the three lead actors and the director?

Each movie becomes a term-count vector in a 5,000-dimensional space, and the recommendations are the vectors with the smallest angle to the chosen movie (cosine similarity).

```
$ python recommender.py "The Godfather"
                   title  year  similarity
  The Godfather: Part II  1974       0.390
              Blood Ties  2013       0.302
              Easy Money  2010       0.292
             Nine Queens  2000       0.267
Amidst the Devil's Wings  2014       0.253
```

## Issues in the course code

Following the lessons step by step, I found three problems in the original code:

1. Join on the title column. The dataset has repeated titles (two *Batman*, two *The Host*, two *Out of the Blue*), and the merge creates 6 rows with the wrong cast. I joined on the movie id, with `validate='one_to_one'`.
2. Stemming before stop words. After stemming, *this* becomes *thi*, *was* becomes *wa*, and the stop word list no longer recognizes them. I reversed the order.
3. Index used as a position. After the `dropna`, the index label is no longer the movie's position in the similarity matrix. For 45% of the movies the function returned another movie's recommendations: *The Godfather* got those of *Flashdance*. The last three movies in the dataset raised an error.

![Index shift](figures/index-shift.png)

## Results

Without user history there is no ground truth. To get a number, I removed the genres from the tags and counted how many recommendations share at least one genre with the source movie.

![Evaluation](figures/genre-evaluation.png)

- Picking 5 movies at random, 50% already share some genre. That is the floor.
- The index bug costs almost 7 points: the course pipeline gets 62.8%, and 69.7% with the index fixed. My version, with counts, gets 69.4%, a tie.
- Euclidean distance lands below random: with counts, it pairs movies with short text, not movies on the same subject.
- TF-IDF gains 1.7 points, but in the examples the effect is mixed. It is available as an option (`--tfidf`).

![Cosine and Euclidean distance](figures/euclidean-vs-cosine.png)

## Files

| file | contents |
|---|---|
| [movie-recommendation.ipynb](movie-recommendation.ipynb) | the full project, following the order of the lessons |
| [recommender.py](recommender.py) | loading, text preparation, vectorization and recommendation; also runs from the terminal |
| [test_recommender.py](test_recommender.py) | tests (cosine against sklearn, the three issues above, title lookup) |
| `data/` | *TMDB 5000 Movie Dataset*, compressed |

## How to run

```
pip install -r ../../requirements.txt
python recommender.py "Jurassic World"
python recommender.py "Batman" --year 1989 -n 10
python recommender.py "Finding Nemo" --tfidf
python -m pytest
```

Project 1 of the Applied Mathematics and Statistics course, Data Science Academy.
