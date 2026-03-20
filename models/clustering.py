import pandas as pd
import numpy as np
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score


class ClusteringModel:
    def __init__(self):
        self.model: KMeans | None = None
        self.scaler = StandardScaler()
        self.n_clusters: int | None = None
    
    def find_optimal_k(self, X, max_k=8, min_k=2):
        inertias: list[float] = []
        silhouette_scores_list: list[float] = []
        k_range = range(min_k, min(max_k + 1, len(X) // 10 + 2))
        
        X_scaled = self.scaler.fit_transform(X)
        
        for k in k_range:
            kmeans = KMeans(n_clusters=k, random_state=42, n_init="auto")
            kmeans.fit(X_scaled)
            
            inertia_val = kmeans.inertia_
            if inertia_val is not None:
                inertias.append(float(inertia_val))
            score = silhouette_score(X_scaled, kmeans.labels_, sample_size=min(1000, len(X)))
            silhouette_scores_list.append(float(score))
        
        best_k_idx = np.argmax(silhouette_scores_list)
        optimal_k = list(k_range)[best_k_idx]
        
        return {
            'k_values': list(k_range),
            'inertias': inertias,
            'silhouette_scores': silhouette_scores_list,
            'optimal_k': int(optimal_k)
        }
    
    def fit(self, X, n_clusters=None, max_k=8, min_k=2):
        if n_clusters is None:
            opt_result = self.find_optimal_k(X, max_k=max_k, min_k=min_k)
            n_clusters = int(opt_result['optimal_k'])
            self.optimal_info = opt_result
        else:
            self.optimal_info = None
        
        self.n_clusters = n_clusters
        
        X_scaled = self.scaler.fit_transform(X)
        
        self.model = KMeans(n_clusters=n_clusters, random_state=42, n_init="auto")
        labels = self.model.fit_predict(X_scaled)
        
        cluster_stats = self._analyze_clusters(X, labels)
        
        sil_score = silhouette_score(X_scaled, labels, sample_size=min(1000, len(X)))
        
        inertia_val: float = 0.0
        if self.model.inertia_ is not None:
            inertia_val = float(self.model.inertia_)
        
        return {
            'labels': labels.tolist(),
            'n_clusters': int(n_clusters),
            'cluster_stats': cluster_stats,
            'silhouette_score': float(sil_score),
            'inertia': inertia_val
        }
    
    def _analyze_clusters(self, X, labels) -> dict:
        df = X.copy()
        df['cluster'] = labels
        
        stats: dict = {}
        for cluster_id in sorted(df['cluster'].unique()):
            cluster_data = df[df['cluster'] == cluster_id].drop('cluster', axis=1)
            
            mean_dict = {str(k): float(v) for k, v in cluster_data.mean().to_dict().items()}
            median_dict = {str(k): float(v) for k, v in cluster_data.median().to_dict().items()}
            
            stats[int(cluster_id)] = {
                'size': int(len(cluster_data)),
                'percentage': float(len(cluster_data) / len(df) * 100),
                'mean': mean_dict,
                'median': median_dict
            }
        
        return stats
    
    def predict(self, X) -> list[int]:
        if self.model is None:
            raise ValueError("Model not trained. Call fit() first.")
        X_scaled = self.scaler.transform(X)
        predictions: np.ndarray = self.model.predict(X_scaled)  # type: ignore[assignment]
        return predictions.tolist()  # type: ignore[union-attr]


def run_clustering(features_df, n_clusters=None, max_k=8):
    model = ClusteringModel()
    results = model.fit(features_df, n_clusters=n_clusters, max_k=max_k)
    return results
