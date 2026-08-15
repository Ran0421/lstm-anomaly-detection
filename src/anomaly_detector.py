import numpy as np
from sklearn.cluster import DBSCAN
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

THRESHOLD_PERCENTILE = 95   # top 5% reconstruction errors = anomalies

def detect_anomalies(errors: np.ndarray, percentile: int = THRESHOLD_PERCENTILE):
    """Flag windows with reconstruction error above threshold"""
    threshold = np.percentile(errors, percentile)
    anomaly_flags  = errors > threshold
    anomaly_indices = np.where(anomaly_flags)[0]

    print(f"Reconstruction error threshold (p{percentile}): {threshold:.6f}")
    print(f"Anomalies detected: {anomaly_flags.sum()} / {len(errors)} windows "
          f"({anomaly_flags.mean()*100:.1f}%)")

    return anomaly_flags, anomaly_indices, threshold

def cluster_anomalies(errors: np.ndarray, anomaly_indices: np.ndarray):
    """
    DBSCAN clustering on anomalous reconstruction errors
    Groups isolated anomalies vs clustered market events
    """
    if len(anomaly_indices) < 10:
        print("Too few anomalies for clustering")
        return None, None

    # Features for clustering: error magnitude + temporal position
    anomaly_errors = errors[anomaly_indices].reshape(-1, 1)
    anomaly_times  = anomaly_indices.reshape(-1, 1)

    features = np.hstack([
        StandardScaler().fit_transform(anomaly_errors),
        StandardScaler().fit_transform(anomaly_times)
    ])

    # DBSCAN — no need to specify number of clusters
    db = DBSCAN(eps=0.5, min_samples=3)
    labels = db.fit_predict(features)

    n_clusters = len(set(labels)) - (1 if -1 in labels else 0)
    n_noise    = (labels == -1).sum()

    print(f"\nDBSCAN Clustering Results:")
    print(f"  Clusters found: {n_clusters}")
    print(f"  Noise points (isolated anomalies): {n_noise}")

    sil_score = None
    if n_clusters > 1:
        sil_score = silhouette_score(features, labels)
        print(f"  Silhouette score: {sil_score:.4f}")
    else:
        print("  Only 1 cluster — silhouette score not applicable")

    return labels, sil_score

def run_full_detection(errors: np.ndarray):
    """Full pipeline: threshold → flag → cluster"""
    anomaly_flags, anomaly_indices, threshold = detect_anomalies(errors)
    labels, sil_score = cluster_anomalies(errors, anomaly_indices)
    return {
        'errors': errors,
        'anomaly_flags': anomaly_flags,
        'anomaly_indices': anomaly_indices,
        'threshold': threshold,
        'cluster_labels': labels,
        'silhouette_score': sil_score
    }