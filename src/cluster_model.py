from pathlib import Path

import joblib
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.datasets import load_iris
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler


MODEL_PATH = Path("models/iris_kmeans.joblib")
RANDOM_STATE = 42


def load_dataset() -> pd.DataFrame:
    iris = load_iris(as_frame=True)
    return iris.data


def cluster() -> None:
    features = load_dataset()

    scaler = StandardScaler()
    scaled_features = scaler.fit_transform(features)

    model = KMeans(
        n_clusters=3,
        n_init=10,
        random_state=RANDOM_STATE,
    )
    cluster_labels = model.fit_predict(scaled_features)

    score = silhouette_score(scaled_features, cluster_labels)
    pca = PCA(n_components=2, random_state=RANDOM_STATE)
    components = pca.fit_transform(scaled_features)

    clustered_data = pd.DataFrame(
        {
            "component_1": components[:, 0],
            "component_2": components[:, 1],
            "cluster": cluster_labels,
        }
    )

    print(f"Silhouette score: {score:.3f}")
    print("\nCluster counts:")
    print(clustered_data["cluster"].value_counts().sort_index())

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {
            "scaler": scaler,
            "pca": pca,
            "model": model,
        },
        MODEL_PATH,
    )
    print(f"\nSaved clustering model to {MODEL_PATH}")


if __name__ == "__main__":
    cluster()
