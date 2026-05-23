# Supervised Learning Model

This repository contains a simple supervised machine learning project using
scikit-learn. It trains a classifier on the Iris dataset, evaluates accuracy,
and saves the trained model artifact.

## Project Structure

```text
.
├── notebooks/
│   └── supervised_learning_model.ipynb
├── src/
│   └── train_model.py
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

## Run The Training Script

```bash
python src/train_model.py
```

The script prints model metrics and saves the trained model to:

```text
models/iris_random_forest.joblib
```

## Open The Notebook

```bash
jupyter notebook notebooks/supervised_learning_model.ipynb
```

## Model

- Problem type: supervised multiclass classification
- Dataset: Iris flower dataset
- Algorithm: Random Forest Classifier
- Evaluation: accuracy and classification report

