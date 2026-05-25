import numpy as np
from geopy.distance import geodesic

def predict(model, scaler, lat, lng):
    """Classifica um novo ponto e calcula a distância até o centro do cluster."""
    point = np.array([[lat, lng]])
    point_scaled = scaler.transform(point)
    cluster = int(model.predict(point_scaled)[0])
    
    centroid_scaled = model.cluster_centers_[cluster]
    centroid_original = scaler.inverse_transform(centroid_scaled.reshape(1, -1))[0]
    
    distance_km = geodesic((lat, lng), (centroid_original[0], centroid_original[1])).km
    
    prediction = {
        "cluster": cluster,
        "distance_km": round(distance_km, 4)
    }
    return prediction
