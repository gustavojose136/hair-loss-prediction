
import os
import joblib
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, classification_report

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PROCESSED_PATH = os.path.join(BASE_DIR, "data", "processed", "hair_loss_clean.csv")
MODEL_PATH = os.path.join(BASE_DIR, "modelo_final.pkl")


def avaliar_modelo(nome, y_true, y_pred):
    acc = accuracy_score(y_true, y_pred)
    prec = precision_score(y_true, y_pred, average="macro", zero_division=0)
    rec = recall_score(y_true, y_pred, average="macro", zero_division=0)
    f1 = f1_score(y_true, y_pred, average="macro", zero_division=0)
    print(f"\n=== {nome} ===")
    print("Acurácia :", acc)
    print("Precision (macro):", prec)
    print("Recall (macro):   ", rec)
    print("F1-score (macro): ", f1)
    print("\nClassification Report:\n", classification_report(y_true, y_pred, zero_division=0))
    return f1


def main():
    print("Lendo dados processados de:", PROCESSED_PATH)
    df = pd.read_csv(PROCESSED_PATH)

    X = df.drop("hair_fall", axis=1)
    y = df["hair_fall"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    modelos = {
        "Regressão Logística": LogisticRegression(max_iter=2000),
        "Árvore de Decisão": DecisionTreeClassifier(random_state=42),
        "Random Forest": RandomForestClassifier(n_estimators=200, random_state=42),
    }

    melhor_modelo = None
    melhor_f1 = -1.0

    for nome, modelo in modelos.items():
        print(f"\nTreinando modelo: {nome}")
        modelo.fit(X_train, y_train)
        y_pred = modelo.predict(X_test)
        f1 = avaliar_modelo(nome, y_test, y_pred)
        if f1 > melhor_f1:
            melhor_f1 = f1
            melhor_modelo = modelo

    if melhor_modelo is not None:
        joblib.dump(melhor_modelo, MODEL_PATH)
        print(f"\nMelhor modelo salvo em: {MODEL_PATH}")
    else:
        print("\nNenhum modelo foi treinado corretamente.")


if __name__ == "__main__":
    main()
