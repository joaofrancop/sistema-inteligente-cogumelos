"""
Classificador — Mushroom (UCI)

Tarefa: classificação supervisionada (mushroom_type = p/e).
Compara Random Forest, SVM e Regressão Logística para prever
se um cogumelo é venenoso (poisonous) ou comestível (edible).

Valores ausentes em stalk-root ("?") são convertidos para NaN
e imputados com a moda dentro do pipeline (sem vazamento entre folds).
"""

from pathlib import Path

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import cross_val_predict, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.svm import LinearSVC

from preprocessamento import (
    FEATURE_COLS,
    LABEL_NAMES,
    TARGET_COL,
    features,
    load_and_prepare,
    missing_stalk_root_stats,
)

BASE_DIR = Path(__file__).resolve().parent
MODELS_DIR = BASE_DIR / "modelos"
RANDOM_STATE = 42


def build_preprocessor(feature_cols: list[str]) -> ColumnTransformer:
    return ColumnTransformer(
        transformers=[
            (
                "cat",
                Pipeline(
                    steps=[
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        ("encoder", OneHotEncoder(handle_unknown="ignore")),
                    ]
                ),
                feature_cols,
            )
        ]
    )


def build_estimators(preprocessor: ColumnTransformer) -> dict[str, Pipeline]:
    return {
        "Random Forest": Pipeline(
            steps=[
                ("preprocessor", preprocessor),
                (
                    "classifier",
                    RandomForestClassifier(
                        n_estimators=100, random_state=RANDOM_STATE, n_jobs=-1
                    ),
                ),
            ]
        ),
        "SVM": Pipeline(
            steps=[
                ("preprocessor", preprocessor),
                (
                    "classifier",
                    LinearSVC(C=1.0, random_state=RANDOM_STATE, max_iter=2000),
                ),
            ]
        ),
        "Regressão Logística": Pipeline(
            steps=[
                ("preprocessor", preprocessor),
                (
                    "classifier",
                    LogisticRegression(max_iter=1000, random_state=RANDOM_STATE),
                ),
            ]
        ),
    }


def main() -> None:
    df = load_and_prepare()
    X = features(df)
    y = df[TARGET_COL]
    stats = missing_stalk_root_stats(df)

    print("Tarefa selecionada: CLASSIFICAÇÃO (supervisionada)")
    print(
        "Justificativa: o dataset possui rótulo mushroom_type (p/e); "
        "o objetivo é prever venenosidade de cogumelos desconhecidos."
    )
    print(f"\nDataset: {len(df)} amostras")
    print(f"Distribuição do alvo: {dict(y.value_counts())}")
    print(
        f"stalk-root incompleto: {stats['missing']} de {stats['total']} "
        f"({stats['percent']}%) — imputação por moda no pipeline"
    )
    print(f"Atributos: {len(FEATURE_COLS)} características morfológicas")
    print("Avaliação: validação cruzada (5 folds)")

    preprocessor = build_preprocessor(FEATURE_COLS)
    estimators = build_estimators(preprocessor)

    results: list[tuple[str, float, Pipeline]] = []

    for name, pipeline in estimators.items():
        print(f"\nAvaliando {name}...")
        scores = cross_val_score(pipeline, X, y, cv=5, scoring="accuracy")
        acc = scores.mean()
        results.append((name, acc, pipeline))
        print(f"  Acurácia (CV): {acc:.4f}")

    results.sort(key=lambda item: item[1], reverse=True)
    best_name, best_acc, best_model = results[0]

    y_pred = cross_val_predict(best_model, X, y, cv=5)
    target_names = [f"{code} ({LABEL_NAMES[code]})" for code in sorted(y.unique())]

    cm = confusion_matrix(y, y_pred, labels=["e", "p"])
    venenoso_como_comestivel = int(cm[1, 0])
    comestivel_como_venenoso = int(cm[0, 1])

    print(f"\n{'=' * 60}")
    print(f"Melhor estimador: {best_name} (acurácia: {best_acc:.4f})")
    print("=" * 60)
    print(classification_report(y, y_pred, target_names=target_names))
    print("Matriz de confusão (linhas=real, colunas=predito | e, p):")
    print(cm)
    print(
        f"Erros graves (venenoso predito comestível): {venenoso_como_comestivel} — "
        "prioridade máxima neste problema"
    )
    print(
        f"Erros conservadores (comestível predito venenoso): "
        f"{comestivel_como_venenoso}"
    )

    best_model.fit(X, y)

    print("Comparação:")
    for name, acc, _ in results:
        marker = " <-- produção" if name == best_name else ""
        print(f"  {name}: {acc:.4f}{marker}")

    MODELS_DIR.mkdir(exist_ok=True)
    model_path = MODELS_DIR / "modelo_mushroom.joblib"
    joblib.dump(best_model, model_path)
    print(f"\nModelo salvo em: {model_path}")
    print("Execute inferencia.py para classificar um cogumelo desconhecido.")


if __name__ == "__main__":
    main()
