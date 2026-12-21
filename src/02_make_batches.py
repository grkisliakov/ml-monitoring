"""Этап 2: поток из 20 производственных батчей с нарастающим дрифтом.

Production pool (test из этапа 1, ~9.8k строк) перемешивается с seed=42
и режется на 20 последовательных батчей по ~488 строк.

  - батчи 1-9: без изменений (clean);
  - батчи 10-20: дрифт нарастает линейно, strength = (batch-9)/11:
      age += round(5 * strength) лет ко всем строкам батча;
      flip негативных (<=50K) строк в >50K: доля 0.30 * strength от негативов.

Итог на последнем батче: age +5 лет, доля positives ~24% -> ~47%.

Запуск:  python src/02_make_batches.py
Артефакты: data/batches/batch_XX.csv (локально), reports/batches_summary.json
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from common import (
    POSITIVE_LABEL,
    TARGET_COL,
    TARGET_COL_RAW,
    load_adult,
    stratified_split,
)

ROOT = Path(__file__).resolve().parent.parent
SEED = 42
N_BATCHES = 20
DRIFT_START_BATCH = 10  # 1-based: с этого батча начинается дрифт
MAX_AGE_SHIFT = 5
MAX_FLIP_FRACTION = 0.30  # доля негативных строк, переводимых в positive на max дрифте


def drift_strength(batch_number: int) -> float:
    """Сила дрифта батча: 0 до DRIFT_START_BATCH-1, далее линейно до 1.0."""
    if batch_number < DRIFT_START_BATCH:
        return 0.0
    return min((batch_number - (DRIFT_START_BATCH - 1)) / (N_BATCHES - DRIFT_START_BATCH + 1), 1.0)


def apply_drift(batch: pd.DataFrame, age_shift: int, flip_fraction: float, seed: int) -> pd.DataFrame:
    """Применить дрифт к копии батча: сдвиг age и flip negative->positive."""
    out = batch.copy()
    out["age"] = out["age"] + age_shift
    if flip_fraction > 0:
        rng = np.random.default_rng(seed)
        negative_idx = out.index[out[TARGET_COL] == 0].to_numpy()
        n_flip = int(round(len(negative_idx) * flip_fraction))
        flip_idx = rng.choice(negative_idx, size=n_flip, replace=False)
        out.loc[flip_idx, TARGET_COL] = 1
        out.loc[flip_idx, TARGET_COL_RAW] = POSITIVE_LABEL
    return out


def main() -> None:
    df = load_adult()
    _, pool = stratified_split(df)
    pool = pool.sample(frac=1.0, random_state=SEED).reset_index(drop=True)

    batches_dir = ROOT / "data" / "batches"
    batches_dir.mkdir(parents=True, exist_ok=True)

    chunks = np.array_split(np.arange(len(pool)), N_BATCHES)
    summary = []
    for idx, rows_idx in enumerate(chunks):
        batch_number = idx + 1
        strength = drift_strength(batch_number)
        age_shift = int(round(MAX_AGE_SHIFT * strength))
        flip_fraction = MAX_FLIP_FRACTION * strength

        raw = pool.iloc[rows_idx].reset_index(drop=True)
        drifted = apply_drift(raw, age_shift, flip_fraction, seed=SEED + batch_number)
        n_flipped = int(drifted[TARGET_COL].sum() - raw[TARGET_COL].sum())

        drifted.to_csv(batches_dir / f"batch_{batch_number:02d}.csv", index=False)
        summary.append(
            {
                "batch": batch_number,
                "n": int(len(drifted)),
                "strength": strength,
                "age_shift_years": age_shift,
                "flip_fraction_of_negatives": flip_fraction,
                "n_flipped": n_flipped,
                "age_mean": float(drifted["age"].mean()),
                "positive_share": float(drifted[TARGET_COL].mean()),
                "female_share": float((drifted["sex"] == "female").mean()),
            }
        )

    (ROOT / "reports" / "batches_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    for row in summary:
        if row["batch"] in (1, 5, 9, 10, 15, 20):
            print(f"batch {row['batch']:>2}: age_mean={row['age_mean']:.1f} "
                  f"(+{row['age_shift_years']})  positive={row['positive_share']:.3f} "
                  f"flipped={row['n_flipped']}")
    print(f"Saved {N_BATCHES} batches to data/batches/ and reports/batches_summary.json")


if __name__ == "__main__":
    main()
