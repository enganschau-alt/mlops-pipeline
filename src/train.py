from sklearn.cluster import KMeans

def train_model(features, n_clusters, random_state=42):
    """Treina um modelo KMeans com o número especificado de clusters."""
    model = KMeans(n_clusters=n_clusters, random_state=random_state, n_init=10) # n_init para evitar warning
    model.fit(features)
    return model
