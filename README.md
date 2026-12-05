<div align="center">

# BookVerse | Hybrid Book Recommender

**Explore a 10,000-book catalog with cluster-aware, content-based recommendations.**

[![Python](https://img.shields.io/badge/Python-3.x-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Streamlit](https://img.shields.io/badge/UI-Streamlit-FF4B4B?logo=streamlit&logoColor=white)](https://streamlit.io/)
[![scikit-learn](https://img.shields.io/badge/ML-scikit--learn-F7931E?logo=scikitlearn&logoColor=white)](https://scikit-learn.org/)

[Overview](#overview) · [Features](#features) · [How-it-works](#how-it-works) · [Run-locally](#run-locally) · [Project-files](#project-files) · [References](#references)

</div>

<p align="center">
  <a href="assets/landing%20page.png"><img src="assets/landing%20page.png" alt="BookVerse book recommendation app showing its search controls and a selected book" width="900"></a>
</p>

## Overview

BookVerse is an interactive Streamlit book-discovery app. Choose a book as a seed, adjust the genre-versus-popularity balance, limit results to the same cluster or browse all clusters, and select how many recommendations to display.

The repository includes a pre-trained model artifact, so the app can be run without downloading or training the model again.

## Contents

- [Features](#features)
- [How it works](#how-it-works)
- [Run locally](#run-locally)
- [Training the model](#training-the-model)
- [Project files](#project-files)
- [References](#references)

## Features

- Search and select a seed book from the catalog.
- Blend genre/tag similarity with similarity across the numeric and reduced-text feature matrix.
- Filter recommendations to the seed book's cluster or include all clusters.
- Choose 5, 10, or 15 results.
- View book covers, authors, ratings, cluster labels, genres, and match scores.
- Use the responsive light-theme interface on desktop or mobile.

## How it works

The training notebook combines book rating/popularity metadata with genre and author text. Numeric features are log-scaled where appropriate and standardized. Text is transformed with TF-IDF and reduced with TruncatedSVD to form the clustering feature matrix. Several clustering algorithms are benchmarked, and Optuna tunes the top-performing candidate before the model artifact is saved.

At recommendation time, the app calculates cosine similarity in two spaces and blends the scores using the slider value $\alpha$:

$$
\operatorname{score}(b) = \alpha \cdot \operatorname{cosine}(\text{TF-IDF}_{seed}, \text{TF-IDF}_{b}) + (1 - \alpha) \cdot \operatorname{cosine}(\text{features}_{seed}, \text{features}_{b})
$$

```mermaid
flowchart LR
  A[Goodbooks-10k books and ratings] --> C[Join community tags]
  B[Book tags and tag names] --> C
  C --> D[Build genre and author TF-IDF]
  C --> E[Scale numeric rating and popularity features]
  D --> F[Reduce text with TruncatedSVD]
  E --> G[Combine into 28D feature matrix]
  F --> G
  G --> H[Benchmark clustering models]
  H --> I[Optuna tuning: 40 trials]
  I --> J[Save model, labels, and matrices]
  J --> K[Streamlit app: seed book and controls]
  K --> L[Blend TF-IDF and feature cosine scores]
  L --> M[Apply cluster filter and rank]
  M --> N[Display book recommendations]
```

<p align="center">
  <a href="assets/workflow.png"><img src="assets/workflow.png" alt="BookVerse data preparation, feature engineering, clustering, tuning, and recommendation workflow" width="100%"></a>
</p>

<details>
<summary><strong>Recommendation controls</strong></summary>

- **Seed book:** the title used to find similar books.
- **Genre vs. Popularity Weight:** higher values prioritize TF-IDF similarity; lower values prioritize the combined feature-space similarity.
- **Cluster Scope:** restrict results to the seed's cluster or search across all clusters.
- **Results:** display 5, 10, or 15 recommendations.

</details>

## Run locally

<details open>
<summary><strong>Windows setup</strong></summary>

Run these commands from the project directory:

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
streamlit run app.py
```

</details>

<details>
<summary><strong>macOS / Linux setup</strong></summary>

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
streamlit run app.py
```

</details>

The app expects the pre-trained artifact at `models/book_cluster_recommender.pkl`. It resolves this path relative to `app.py`, so launch it from the project root or another working directory.

## Training the model

The training workflow is in [`notebooks/train_model.ipynb`](notebooks/train_model.ipynb). It downloads the Goodbooks-10k dataset with `kagglehub`, prepares the features, benchmarks clustering models, tunes the selected model with 40 Optuna trials, and writes the artifact to `models/book_cluster_recommender.pkl`.

The notebook needs two additional packages that are not required to run the pre-trained app:

```bash
python -m pip install kagglehub optuna
```

Run the notebook cells from top to bottom in an environment that can access KaggleHub. Training will replace the existing model artifact.

## Project files

| Path | Purpose |
| --- | --- |
| [`app.py`](app.py) | Streamlit interface and hybrid recommendation logic |
| [`models/book_cluster_recommender.pkl`](models/book_cluster_recommender.pkl) | Pre-trained books, feature matrices, clustering model, and tuning metadata |
| [`notebooks/train_model.ipynb`](notebooks/train_model.ipynb) | Data preparation, feature engineering, model benchmarking, tuning, and artifact export |
| [`assets/`](assets/) | App screenshots and project workflow illustration |
| [`requirements.txt`](requirements.txt) | Runtime dependencies |

## References

- [Goodbooks-10k dataset on Kaggle](https://www.kaggle.com/datasets/zygmunt/goodbooks-10k)
- [Streamlit documentation](https://docs.streamlit.io/)
- [scikit-learn documentation](https://scikit-learn.org/stable/)
- [Optuna documentation](https://optuna.readthedocs.io/)

---

<p align="center">Built by <strong>Vinay Kumar</strong> · <a href="mailto:vk8964210@gmail.com">Email</a> · <a href="https://www.linkedin.com/in/vinay-kumar0805/">LinkedIn</a> · <a href="https://github.com/vinaysingh-05">GitHub</a></p>
