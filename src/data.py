import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

def load_data(filepath):
    """Carrega os dados de um arquivo CSV."""
    df = pd.read_csv(filepath)
    return df[['lat', 'lng']].values

def prepare_features(points):
    """Normaliza as features usando StandardScaler."""
    scaler = StandardScaler()
    features = scaler.fit_transform(points)
    return features, scaler
