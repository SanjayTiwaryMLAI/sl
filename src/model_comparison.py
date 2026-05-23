from pathlib import Path

import pandas as pd
from sklearn.datasets import load_iris
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier


RESULTS_PATH = Path("results/model_comparison.csv")
RANDOM_STATE = 42


def build_models() -> dict[str, Pipeline]:
    return {
        "Logistic Regression": Pipeline(
            [
                ("scaler", StandardScaler()),
                ("model", LogisticRegression(max_iter=1000, random_state=RANDOM_STATE)),
            ]
        ),
        "K-Nearest Neighbors": Pipeline(
            [
                ("scaler", StandardScaler()),
                ("model", KNeighborsClassifier(n_neighbors=5)),
            ]
        ),
        "Support Vector Machine": Pipeline(
            [
                ("scaler", StandardScaler()),
                ("model", SVC(kernel="rbf", random_state=RANDOM_STATE)),
            ]
        ),
        "Decision Tree": Pipeline(
            [
                ("model", DecisionTreeClassifier(random_state=RANDOM_STATE)),
            ]
        ),
        "Random Forest": Pipeline(
            [
                ("model", RandomForestClassifier(n_estimators=100, random_state=RANDOM_STATE)),
            ]
        ),
    }


def compare_models() -> pd.DataFrame:
    iris = load_iris(as_frame=True)
    features = iris.data
    target = iris.target

    cross_validator = StratifiedKFold(
        n_splits=5,
        shuffle=True,
        random_state=RANDOM_STATE,
    )

    rows = []
    for name, model in build_models().items():
        scores = cross_validate(
            model,
            features,
            target,
            cv=cross_validator,
            scoring=["accuracy", "f1_macro"],
        )
        rows.append(
            {
                "model": name,
                "accuracy_mean": scores["test_accuracy"].mean(),
                "accuracy_std": scores["test_accuracy"].std(),
                "f1_macro_mean": scores["test_f1_macro"].mean(),
                "f1_macro_std": scores["test_f1_macro"].std(),
                "fit_time_mean": scores["fit_time"].mean(),
            }
        )

    results = pd.DataFrame(rows).sort_values(
        by=["accuracy_mean", "f1_macro_mean"],
        ascending=False,
    )
    return results


def main() -> None:
    results = compare_models()

    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    results.to_csv(RESULTS_PATH, index=False)

    print(results.to_string(index=False, float_format="{:.3f}".format))
    print(f"\nSaved comparison results to {RESULTS_PATH}")


if __name__ == "__main__":
    main()

