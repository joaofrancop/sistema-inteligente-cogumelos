"""
Pré-processamento — Mushroom (UCI)

Carrega mushroom.csv e trata valores ausentes em stalk-root ("?").

Decisão adotada: converter "?" em NaN e imputar com a moda dentro
do pipeline sklearn (most_frequent), calculada por fold de treino.
Motivo: em testes comparativos, essa estratégia com SVM produziu
apenas 8 erros graves (venenoso→comestível) contra 72 quando "?"
era mantido como categoria — trade-off aceito em favor da segurança.
"""

from pathlib import Path

import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "mushroom.csv"

TARGET_COL = "mushroom_type"
MISSING_TOKEN = "?"
STALK_ROOT_COL = "stalk-root"

FEATURE_COLS = [
    "cap-shape",
    "cap-surface",
    "cap-color",
    "bruises",
    "odor",
    "gill-attachment",
    "gill-spacing",
    "gill-size",
    "gill-color",
    "stalk-shape",
    "stalk-root",
    "stalk-surface-above-ring",
    "stalk-surface-below-ring",
    "stalk-color-above-ring",
    "stalk-color-below-ring",
    "veil-type",
    "veil-color",
    "ring-number",
    "ring-type",
    "spore-print-color",
    "population",
    "habitat",
]

LABEL_NAMES = {
    "p": "poisonous",
    "e": "edible",
}


def load_and_prepare() -> pd.DataFrame:
    df = pd.read_csv(DATA_PATH, sep=";")
    df[FEATURE_COLS] = df[FEATURE_COLS].astype(str)
    df.loc[df[STALK_ROOT_COL] == MISSING_TOKEN, STALK_ROOT_COL] = np.nan
    return df


def features(df: pd.DataFrame) -> pd.DataFrame:
    return df[FEATURE_COLS]


def missing_stalk_root_stats(df: pd.DataFrame) -> dict[str, int | float]:
    raw = pd.read_csv(DATA_PATH, sep=";")
    missing = int((raw[STALK_ROOT_COL] == MISSING_TOKEN).sum())
    total = len(raw)
    return {
        "total": total,
        "missing": missing,
        "percent": round(100 * missing / total, 2),
    }
