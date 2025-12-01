
import os
import pandas as pd

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW_PATH = os.path.join(BASE_DIR, "data", "raw", "hair_loss.csv")
PROCESSED_PATH = os.path.join(BASE_DIR, "data", "processed", "hair_loss_clean.csv")


def main():
    print("Lendo dados brutos de:", RAW_PATH)
    df = pd.read_csv(RAW_PATH)
    print("Dimensão original:", df.shape)
    print("Valores nulos por coluna:\n", df.isna().sum())
    os.makedirs(os.path.dirname(PROCESSED_PATH), exist_ok=True)
    df.to_csv(PROCESSED_PATH, index=False)
    print("Dados processados salvos em:", PROCESSED_PATH)


if __name__ == "__main__":
    main()
