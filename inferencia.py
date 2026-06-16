"""
Módulo de inferência — Mushroom

Classifica um cogumelo desconhecido como venenoso (p) ou comestível (e).
Valores desconhecidos em stalk-root podem ser informados como "?".
"""

from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from preprocessamento import FEATURE_COLS, LABEL_NAMES, MISSING_TOKEN

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "modelos" / "modelo_mushroom.joblib"


def predict_mushroom(sample: dict) -> dict:
    required = set(FEATURE_COLS)
    missing = required - set(sample.keys())
    if missing:
        raise ValueError(f"Atributos faltando: {sorted(missing)}")

    row = pd.DataFrame([{col: str(sample[col]) for col in FEATURE_COLS}])
    row.loc[row["stalk-root"] == MISSING_TOKEN, "stalk-root"] = np.nan

    model = joblib.load(MODEL_PATH)
    code = model.predict(row)[0]
    return {
        "code": code,
        "label": LABEL_NAMES[code],
        "poisonous": code == "p",
        "edible": code == "e",
    }


def main() -> None:
    # Exemplo: cogumelo comestível do dataset (linha 2), stalk-root conhecido
    exemplo_comestivel = {
        "cap-shape": "x",
        "cap-surface": "s",
        "cap-color": "y",
        "bruises": "t",
        "odor": "a",
        "gill-attachment": "f",
        "gill-spacing": "c",
        "gill-size": "b",
        "gill-color": "k",
        "stalk-shape": "e",
        "stalk-root": "c",
        "stalk-surface-above-ring": "s",
        "stalk-surface-below-ring": "s",
        "stalk-color-above-ring": "w",
        "stalk-color-below-ring": "w",
        "veil-type": "p",
        "veil-color": "w",
        "ring-number": "o",
        "ring-type": "p",
        "spore-print-color": "n",
        "population": "n",
        "habitat": "g",
    }

    # Exemplo: cogumelo venenoso com stalk-root desconhecido ("?")
    exemplo_venenoso = {
        "cap-shape": "x",
        "cap-surface": "s",
        "cap-color": "n",
        "bruises": "t",
        "odor": "p",
        "gill-attachment": "f",
        "gill-spacing": "c",
        "gill-size": "n",
        "gill-color": "k",
        "stalk-shape": "e",
        "stalk-root": "?",
        "stalk-surface-above-ring": "s",
        "stalk-surface-below-ring": "s",
        "stalk-color-above-ring": "w",
        "stalk-color-below-ring": "w",
        "veil-type": "p",
        "veil-color": "w",
        "ring-number": "o",
        "ring-type": "p",
        "spore-print-color": "k",
        "population": "s",
        "habitat": "u",
    }

    for titulo, amostra in [
        ("Cogumelo comestível (exemplo)", exemplo_comestivel),
        ("Cogumelo venenoso com stalk-root desconhecido", exemplo_venenoso),
    ]:
        print(f"\n{titulo}:")
        for key, value in amostra.items():
            print(f"  {key}: {value}")

        resultado = predict_mushroom(amostra)
        print(
            f"\nPredição: {resultado['code']} ({resultado['label']}) — "
            f"venenoso={resultado['poisonous']}, comestível={resultado['edible']}"
        )


if __name__ == "__main__":
    main()
