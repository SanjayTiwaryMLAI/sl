# Machine Learning Models

This repository contains simple supervised and unsupervised machine learning
projects using scikit-learn. The examples use the Iris dataset so they can run
without external data downloads.

## Project Structure

```text
.
├── notebooks/
│   ├── supervised_learning_model.ipynb
│   └── unsupervised_learning_model.ipynb
├── src/
│   ├── train_model.py
│   └── cluster_model.py
├── models/
├── requirements.txt
├── .gitignore
└── LICENSE
```

## Setup

Create and activate a virtual environment:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

## Run The Supervised Training Script

```bash
python src/train_model.py
```

The script prints model metrics and saves the trained model to:

```text
models/iris_random_forest.joblib
```

## Run The Unsupervised Clustering Script

```bash
python src/cluster_model.py
```

The script prints clustering metrics and saves the trained clustering model to:

```text
models/iris_kmeans.joblib
```

## Open The Notebooks

```bash
jupyter notebook notebooks/supervised_learning_model.ipynb
jupyter notebook notebooks/unsupervised_learning_model.ipynb
```

## Supervised Model

- Problem type: supervised multiclass classification
- Dataset: Iris flower dataset
- Algorithm: Random Forest Classifier
- Evaluation: accuracy and classification report

## Unsupervised Model

- Problem type: unsupervised clustering
- Dataset: Iris flower dataset
- Algorithm: K-Means Clustering
- Evaluation: silhouette score and cluster visualization
