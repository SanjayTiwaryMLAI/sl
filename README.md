# Machine Learning Models

This repository contains simple supervised and unsupervised machine learning
projects using scikit-learn. The examples use the Iris dataset so they can run
without external data downloads.

## Project Structure

```text
.
├── notebooks/
│   ├── supervised_learning_model.ipynb
│   ├── unsupervised_learning_model.ipynb
│   └── model_comparison_experiment.ipynb
├── src/
│   ├── train_model.py
│   ├── cluster_model.py
│   └── model_comparison.py
├── results/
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

## Run The Model Comparison Experiment

```bash
python src/model_comparison.py
```

The script compares multiple algorithms with 5-fold cross-validation and saves
the result table to:

```text
results/model_comparison.csv
```

## Open The Notebooks

```bash
jupyter notebook notebooks/supervised_learning_model.ipynb
jupyter notebook notebooks/unsupervised_learning_model.ipynb
jupyter notebook notebooks/model_comparison_experiment.ipynb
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

## Model Comparison Experiment

- Algorithms: Logistic Regression, K-Nearest Neighbors, SVM, Decision Tree, Random Forest
- Validation: 5-fold stratified cross-validation
- Metrics: accuracy, macro F1, fit time
- Output: ranked CSV results table
