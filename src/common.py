"""Общие утилиты: загрузка Adult Census и сплит train/production.

Adult Census (OpenML, версия 2): 48 842 строки, таргет class
(<=50K / >50K). Версия 2 фиксируется явно: в версии 1 числовые признаки
закодированы категориями (age кодами 0-4), что не позволяет работать
с дрифтом в годах.

Обработка при загрузке:
  - target_high_income = 1 для class == ">50K" (positive class);
  - fnlwgt удаляется: это вес сэмпла Census, а не признак человека;
  - sex нормируется к male/female;
  - пропуски в категориальных полях ("?" в исходнике Census) -> "Unknown".
"""

import warnings

import pandas as pd
from sklearn.datasets import fetch_openml
from sklearn.model_selection import train_test_split

TARGET_COL_RAW = "class"
POSITIVE_LABEL = ">50K"
TARGET_COL = "target_high_income"
SEED = 42

FEATURE_EXCLUDE = {TARGET_COL_RAW, TARGET_COL, "fnlwgt"}
UNKNOWN_CATEGORY = "Unknown"


def load_adult() -> pd.DataFrame:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        frame = fetch_openml("adult", version=2, as_frame=True).frame
    df = frame.copy()
    df[TARGET_COL] = (df[TARGET_COL_RAW].astype(str) == POSITIVE_LABEL).astype(int)
    df = df.drop(columns=[col for col in ("fnlwgt",) if col in df.columns])
    df["sex"] = df["sex"].astype(str).str.lower()
    for col in df.columns:
        if str(df[col].dtype) in ("category", "object") and col != TARGET_COL_RAW:
            df[col] = df[col].astype(object).where(df[col].notna(), UNKNOWN_CATEGORY)
    return df


def feature_columns(df: pd.DataFrame) -> list[str]:
    return [c for c in df.columns if c not in FEATURE_EXCLUDE]


def categorical_columns(df: pd.DataFrame) -> list[str]:
    cols = feature_columns(df)
    return [c for c in cols if str(df[c].dtype) in ("category", "object")]


def stratified_split(df: pd.DataFrame, test_size: float = 0.2, seed: int = SEED):
    """Стратифицированный train/production split (доля >50K сохраняется)."""
    return train_test_split(
        df,
        test_size=test_size,
        random_state=seed,
        stratify=df[TARGET_COL],
    )
