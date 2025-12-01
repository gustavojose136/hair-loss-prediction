
import os
import joblib
import pandas as pd

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_PATH = os.path.join(BASE_DIR, "modelo_final.pkl")


def main():
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(
            f"Arquivo de modelo não encontrado em {MODEL_PATH}. "
            "Rode primeiro o script train_model.py."
        )

    model = joblib.load(MODEL_PATH)
    print("Modelo carregado de:", MODEL_PATH)

    novo_paciente = pd.DataFrame(
        {
            "total_protein": [250],
            "total_keratine": [200],
            "hair_texture": [30],
            "vitamin": [300],
            "manganese": [200],
            "iron": [100],
            "calcium": [250],
            "body_water_content": [35],
            "stress_level": [60],
            "liver_data": [200],
        }
    )

    print("\nNovo paciente:")
    print(novo_paciente)

    pred = model.predict(novo_paciente)[0]
    print(f"\nSeveridade prevista (hair_fall): {pred}")


if __name__ == "__main__":
    main()
