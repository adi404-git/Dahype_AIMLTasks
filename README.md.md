# Sphere Recommendation System (`Dahype_AIMLTasks`)

A multi-stage recommendation system built to predict the next spheres a user will join based on historical interaction data. This repository progresses from simple baselines to matrix factorization, closed-form linear models, and a hybrid logistic-regression ranker.

> **Research Writeup & Learning Notes:** For my full learning progression, key takeaways, side experiments , and references, see [`AIML_RecommendationSys_ResearchDoc.md`](./AIML_RecommendationSys_ResearchDoc.md) (or download the Word version [`AIML_RecommendationSys_ResearchDoc.docx`](./AIML_RecommendationSys_ResearchDoc.docx)).
## Dataset & Split

Using GroupLens **MovieLens Latest Small (`ml-latest-small`)** as a proxy dataset (`ratings.csv` and `movies.csv` representing user–sphere joins and tags):

* **Total interactions:** 100,836 across **610 users** and **9,724 spheres**

* **Preprocessing:** Sorted chronologically by `["userId", "timestamp"]` and deduplicated `["userId", "movieId"]` pairs prior to splitting to prevent leakage.

* **Per-user 70 / 10 / 20 temporal split:**

  * Train: **70,312** interactions

  * Validation: **10,107** interactions (split 50/50 by user into **305 fit users** and **305 held-out users** for fair hybrid ranker tuning)

  * Test: **20,417** interactions across all **610 users**

## Models Implemented

1. **Global Popularity** — Baseline ranking by overall join count.

2. **Content-Based Filtering** — Sphere similarity using tags/genre metadata.

3. **Item-Based Collaborative Filtering (Item-CF)** — Co-occurrence similarity across user interaction histories.

4. **Alternating Least Squares (ALS)** — Weighted matrix factorization for implicit feedback (Hu et al., 2008).

5. **EASE** — *Embarrassingly Shallow Autoencoders* (Steck, 2019); closed-form Ridge regression with a zero-diagonal constraint.

6. **Hybrid Ranker** — Logistic-regression second-stage ranker combining scores from all five standalone models into a single ranking.

## Evaluation & Final Test Results

All models are evaluated using the same `evaluate_recs` pipeline on `Recall@10`, `NDCG@10`, `HitRate@10`, and `Coverage`.

On the **610-user held-out test set**, the **Hybrid Ranker** achieved the top score across the board:

* **Recall@10:** `0.0703`

* **NDCG@10:** `0.1321`

* **HitRate@10:** `0.5541`

* **Coverage:** `0.0978`

*(See `Untitled.ipynb` for the full comparison table and bar charts across all six models on both validation and test splits.)*

## Repository Structure

```
├── Untitled.ipynb                 # Full end-to-end code, training, evaluation & charts
├── AIML_RecommendationSys_ResearchDoc.md # Research writeup, takeaways & full references
└── README.md                             # Project overview and usage

```

## How to Run

1. Clone the repository:

   ```
   git clone https://github.com/adi404-git/Dahype_AIMLTasks.git
   cd Dahype_AIMLTasks
   
   ```

2. Ensure you have Python with standard data science libraries installed (`pandas`, `numpy`, `scikit-learn`, `scipy`, `matplotlib`, and Jupyter).

3. Place the `ml-latest-small` dataset (`ratings.csv`, `movies.csv`) in the expected directory path inside the notebook.

4. Open and run `Untitled.ipynb` top-to-bottom.

## References

* **Google ML Crash Course & Recommendation Systems Course** — [developers.google.com/machine-learning/recommendation](https://developers.google.com/machine-learning/recommendation)

* **EASE:** Steck, H. (2019). *Embarrassingly Shallow Autoencoders for Sparse Data.* ([arXiv:1905.03375](https://arxiv.org/pdf/1905.03375))

* **Twitter Algorithm:** [github.com/twitter/the-algorithm](https://github.com/twitter/the-algorithm/tree/main)