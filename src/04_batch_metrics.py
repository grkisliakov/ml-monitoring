"""Этап 4: per-batch метрики качества и fairness по потоку батчей.

Для каждого батча (этап 2) моделью CatBoost считаются:
  - F1 / precision / recall по positive классу (>50K) и rolling-F1 (окно 3);
  - fairness по sex: Demographic Parity Difference (разница долей
    предсказанных >50K) и Equal Opportunity Difference (разница TPR
    среди фактических >50K), F1 по группам.

Итог пишется в reports/batch_metrics.json — вход для streaming-exporter'а
на этапе 5. Также считаются пулы clean (батчи 1-9) и drift (18-20).

Запуск:  python src/04_batch_metrics.py
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier, Pool
from sklearn.metrics import f1_score, precision_score, recall_score

from common import TARGET_COL, categorical_columns, feature_columns, load_adult

ROOT = Path(__file__).resolve().parent.parent
THRESHOLD = 0.5
ROLLING_WINDOW = 3


def fairness_by_sex(df: pd.DataFrame, pred: np.ndarray) -> dict:
    actual_positive = df[TARGET_COL].to_numpy() == 1
    groups = {}
    for sex in ("male", "female"):
        mask = df["sex"].to_numpy() == sex
        pos_mask = mask & actual_positive
        groups[sex] = {
            "n": int(mask.sum()),
            "selection_rate_predicted_positive": float(pred[mask].mean()) if mask.any() else None,
            "tpr_among_actual_positive": float(pred[pos_mask].mean()) if pos_mask.any() else None,
            "f1_positive": float(f1_score(df[TARGET_COL].to_numpy()[mask], pred[mask], zero_division=0))
            if mask.any()
            else None,
        }
    dpd = abs(
        groups["male"]["selection_rate_predicted_positive"]
        - groups["female"]["selection_rate_predicted_positive"]
    )
    eod = abs(
        groups["male"]["tpr_among_actual_positive"] - groups["female"]["tpr_among_actual_positive"]
    )
    return {
        "groups": groups,
        "demographic_parity_difference": float(dpd),
        "equal_opportunity_difference": float(eod),
    }


def quality_metrics(df: pd.DataFrame, pred: np.ndarray) -> dict:
    y = df[TARGET_COL].to_numpy()
    return {
        "f1_positive": float(f1_score(y, pred, zero_division=0)),
        "precision_positive": float(precision_score(y, pred, zero_division=0)),
        "recall_positive": float(recall_score(y, pred, zero_division=0)),
    }


def evaluate(name: str, df: pd.DataFrame, model, features, cat_idx) -> dict:
    proba = model.predict_proba(Pool(df[features], cat_features=cat_idx))[:, 1]
    pred = (proba >= THRESHOLD).astype(int)
    result = {"dataset": name, "n": int(len(df)), **quality_metrics(df, pred)}
    result.update(fairness_by_sex(df, pred))
    return result


def load_batch(number: int) -> pd.DataFrame:
    return pd.read_csv(ROOT / "data" / "batches" / f"batch_{number:02d}.csv")


def main() -> None:
    full = load_adult()
    features = feature_columns(full)
    cat_idx = [features.index(c) for c in categorical_columns(full)]

    model = CatBoostClassifier()
    model.load_model(ROOT / "models" / "catboost_adult.cbm")

    alert_threshold = json.loads((ROOT / "reports" / "metrics.json").read_text(encoding="utf-8"))[
        "alert_f1_threshold"
    ]
    batches_summary = {
        row["batch"]: row
        for row in json.loads((ROOT / "reports" / "batches_summary.json").read_text(encoding="utf-8"))
    }

    batches = []
    f1_history: list[float] = []
    for number in range(1, 21):
        df = load_batch(number)
        result = evaluate(f"batch_{number:02d}", df, model, features, cat_idx)
        f1_history.append(result["f1_positive"])
        rolling = float(np.mean(f1_history[-ROLLING_WINDOW:]))
        summary_row = batches_summary[number]
        batches.append(
            {
                "batch": number,
                "age_shift_years": summary_row["age_shift_years"],
                "age_mean": summary_row["age_mean"],
                "positive_share": summary_row["positive_share"],
                "f1_rolling3": rolling,
                **result,
            }
        )

    clean_pool = pd.concat([load_batch(n) for n in range(1, 10)], ignore_index=True)
    drift_pool = pd.concat([load_batch(n) for n in (18, 19, 20)], ignore_index=True)
    report = {
        "threshold": THRESHOLD,
        "alert_f1_threshold": alert_threshold,
        "batches": batches,
        "clean_pool": evaluate("clean_pool_batches_1_9", clean_pool, model, features, cat_idx),
        "drift_pool": evaluate("drift_pool_batches_18_20", drift_pool, model, features, cat_idx),
    }

    (ROOT / "reports" / "batch_metrics.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    first_breach = next(
        (b["batch"] for b in batches if b["f1_rolling3"] < alert_threshold), None
    )
    for row in batches:
        if row["batch"] in (1, 5, 9, 10, 15, 20):
            print(
                f"batch {row['batch']:>2}: F1={row['f1_positive']:.3f} "
                f"rolling3={row['f1_rolling3']:.3f} "
                f"DPD={row['demographic_parity_difference']:.3f} EOD={row['equal_opportunity_difference']:.3f}"
            )
    print(f"Alert threshold: {alert_threshold:.3f}; first rolling breach at batch: {first_breach}")
    for pool_name in ("clean_pool", "drift_pool"):
        pool = report[pool_name]
        print(f"[{pool_name}] F1={pool['f1_positive']:.3f} "
              f"DPD={pool['demographic_parity_difference']:.3f} EOD={pool['equal_opportunity_difference']:.3f}")
    print("Saved: reports/batch_metrics.json")


if __name__ == "__main__":
    main()
