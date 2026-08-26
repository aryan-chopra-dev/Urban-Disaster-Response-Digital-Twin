import os
import joblib
import numpy as np
import pandas as pd
from typing import Any, Dict, Tuple
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score, davies_bouldin_score
from src.utils.logger import logger

class ZoneClusteringPipeline:
    """Pipeline for PCA dimensionality reduction and K-Means zone profiling."""

    def __init__(self, n_components: float = 0.95, random_state: int = 42):
        self.n_components = n_components
        self.random_state = random_state
        self.scaler = StandardScaler()
        self.pca = None
        self.kmeans = None
        self.feature_names = []
        self.is_fitted = False

    def fit_pca(self, df_features: pd.DataFrame) -> Dict[str, Any]:
        """Fits StandardScaler and PCA on zone features."""
        logger.info("Fitting PCA for dimensionality reduction...")
        self.feature_names = list(df_features.columns)
        X_scaled = self.scaler.fit_transform(df_features)
        
        self.pca = PCA(n_components=self.n_components, random_state=self.random_state)
        X_pca = self.pca.fit_transform(X_scaled)
        
        explained_variance_ratio = [float(x) for x in self.pca.explained_variance_ratio_]
        cumulative_variance = [float(x) for x in np.cumsum(explained_variance_ratio)]
        
        results = {
            "n_components_selected": self.pca.n_components_,
            "explained_variance_ratio": explained_variance_ratio,
            "cumulative_variance_ratio": cumulative_variance,
            "loadings": pd.DataFrame(
                self.pca.components_.T,
                index=self.feature_names,
                columns=[f"PC{i+1}" for i in range(self.pca.n_components_)]
            ).to_dict()
        }
        
        logger.info("PCA fit complete. %d components explain %.2f%% variance.",
                    self.pca.n_components_, cumulative_variance[-1] * 100)
        return results

    def find_optimal_k(self, df_features: pd.DataFrame, k_range: range = range(2, 11)) -> pd.DataFrame:
        """Evaluates K-Means clustering across k range using Silhouette Score and Davies-Bouldin Index."""
        logger.info("Searching for optimal k in range %s...", list(k_range))
        X_scaled = self.scaler.transform(df_features)
        if self.pca is not None:
            X_transformed = self.pca.transform(X_scaled)
        else:
            X_transformed = X_scaled

        results = []
        for k in k_range:
            km = KMeans(n_clusters=k, random_state=self.random_state, n_init=10)
            labels = km.fit_predict(X_transformed)
            
            sil = float(silhouette_score(X_transformed, labels))
            db = float(davies_bouldin_score(X_transformed, labels))
            inertia = float(km.inertia_)
            
            results.append({
                "k": k,
                "silhouette_score": sil,
                "davies_bouldin_index": db,
                "inertia": inertia
            })
            
        return pd.DataFrame(results)

    def fit_kmeans(self, df_features: pd.DataFrame, k: int = 4) -> Dict[str, Any]:
        """Fits K-Means with optimal k and produces cluster profile centroids."""
        logger.info("Fitting K-Means with k=%d...", k)
        X_scaled = self.scaler.transform(df_features)
        X_transformed = self.pca.transform(X_scaled) if self.pca is not None else X_scaled

        self.kmeans = KMeans(n_clusters=k, random_state=self.random_state, n_init=10)
        labels = self.kmeans.fit_predict(X_transformed)
        self.is_fitted = True

        df_copy = df_features.copy()
        df_copy["cluster"] = labels

        # Compute cluster centroids / mean profiles
        cluster_profiles = df_copy.groupby("cluster").mean().to_dict(orient="index")
        cluster_counts = pd.Series(labels).value_counts().to_dict()

        sil = float(silhouette_score(X_transformed, labels))
        db = float(davies_bouldin_score(X_transformed, labels))

        results = {
            "n_clusters": k,
            "silhouette_score": sil,
            "davies_bouldin_index": db,
            "cluster_counts": cluster_counts,
            "cluster_profiles": cluster_profiles
        }
        
        logger.info("K-Means fit complete. Silhouette: %.4f, Davies-Bouldin: %.4f", sil, db)
        return results

    def predict_cluster(self, df_features: pd.DataFrame) -> np.ndarray:
        """Assigns new zone observations to trained clusters."""
        if not self.is_fitted or self.kmeans is None:
            raise RuntimeError("Pipeline must be fitted before predicting clusters.")
        X_scaled = self.scaler.transform(df_features)
        X_transformed = self.pca.transform(X_scaled) if self.pca is not None else X_scaled
        return self.kmeans.predict(X_transformed)

    def save(self, file_path: str) -> None:
        """Saves pipeline state."""
        os.makedirs(os.path.dirname(file_path), exist_ok=True)
        joblib.dump({
            "scaler": self.scaler,
            "pca": self.pca,
            "kmeans": self.kmeans,
            "feature_names": self.feature_names
        }, file_path)
        logger.info("Saved clustering pipeline to %s", file_path)

    @classmethod
    def load(cls, file_path: str) -> "ZoneClusteringPipeline":
        """Loads pipeline state."""
        data = joblib.load(file_path)
        pipe = cls()
        pipe.scaler = data["scaler"]
        pipe.pca = data["pca"]
        pipe.kmeans = data["kmeans"]
        pipe.feature_names = data["feature_names"]
        pipe.is_fitted = True
        return pipe
