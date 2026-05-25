import json
import os
from src.data import load_data, prepare_features
from src.train import train_model
from src.evaluate import evaluate_model
from src.predict import predict

if __name__ == "__main__":
    # Garante que a pasta 'outputs' exista
    os.makedirs('outputs', exist_ok=True)

    # 1. Carregar e preparar dados
    points = load_data('data/raw/points.csv')
    features, scaler = prepare_features(points)

    # 2. Treinar modelo
    n_clusters = 5
    model = train_model(features, n_clusters)

    # 3. Avaliar modelo
    metrics = evaluate_model(model, features)
    print(f"Métricas do Modelo: {metrics}")

    # 4. Fazer uma predição de exemplo
    lat_test, lng_test = -23.55, -46.63
    sample_prediction = predict(model, scaler, lat_test, lng_test)
    print(f"Predição de Exemplo para ({lat_test}, {lng_test}): {sample_prediction}")

    # Salvar resultados
    output = {"metrics": metrics, "sample_prediction": sample_prediction}
    with open('outputs/metrics.json', 'w') as f:
        json.dump(output, f, indent=2)
    print("Resultados salvos em outputs/metrics.json")
