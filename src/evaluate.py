from sklearn.metrics import silhouette_score

def evaluate_model(model, features):
    """Avalia o modelo KMeans e retorna métricas como inércia e silhouette score."""
    metrics = {
        "inertia": round(model.inertia_, 4),
        "silhouette_score": round(silhouette_score(features, model.labels_), 4),
        "n_clusters": model.n_clusters
    }
    return metrics
