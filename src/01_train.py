"""Этап 1: обучение CatBoost на полном Adult Census.

Positive class = >50K (порог 0.5). Baseline-метрики на production pool
(test до внесения дрифта) записываются в reports/metrics.json; порог
алерта LowF1 = baseline F1 - 0.05 используется streaming-exporter'ом.

Запуск:  python src/01_train.py
Артефакты: models/catboost_adult.cbm (локально), reports/metrics.json
"""

import json
import time
from pathlib import Path

from catboost import CatBoostClassifier, Pool
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score

from common import categorical_columns, feature_columns, load_adult, stratified_split, TARGET_COL

ROOT = Path(__file__).resolve().parent.parent
SEED = 42


def main() -> None:
    started = time.time()
    df = load_adult()
    features = feature_columns(df)
    cat_idx = [features.index(c) for c in categorical_columns(df)]

    train_df, pool_df = stratified_split(df)
    X_train, y_train = train_df[features], train_df[TARGET_COL]
    X_pool, y_pool = pool_df[features], pool_df[TARGET_COL]

    model = CatBoostClassifier(
        iterations=800,
        learning_rate=0.05,
        depth=6,
        random_seed=SEED,
        loss_function="Logloss",
        verbose=0,
    )
    model.fit(
        Pool(X_train, y_train, cat_features=cat_idx),
        eval_set=Pool(X_pool, y_pool, cat_features=cat_idx),
        use_best_model=False,  # фиксированное число итераций, pool не для тюнинга
    )

    proba = model.predict_proba(Pool(X_pool, cat_features=cat_idx))[:, 1]
    pred = (proba >= 0.5).astype(int)
    f1 = float(f1_score(y_pool, pred))

    metrics = {
        "model": "CatBoost",
        "params": {"iterations": 800, "learning_rate": 0.05, "depth": 6, "seed": SEED},
        "positive_class": ">50K",
        "threshold": 0.5,
        "n_train": int(len(X_train)),
        "n_production_pool": int(len(X_pool)),
        "positive_share_pool": float(y_pool.mean()),
        "f1_positive_pool": f1,
        "precision_positive_pool": float(precision_score(y_pool, pred, zero_division=0)),
        "recall_positive_pool": float(recall_score(y_pool, pred, zero_division=0)),
        "roc_auc_pool": float(roc_auc_score(y_pool, proba)),
        "alert_f1_threshold": f1 - 0.05,
        "train_seconds": round(time.time() - started, 1),
    }

    model_path = ROOT / "models" / "catboost_adult.cbm"
    model_path.parent.mkdir(exist_ok=True)
    model.save_model(model_path)

    reports_dir = ROOT / "reports"
    reports_dir.mkdir(exist_ok=True)
    (reports_dir / "metrics.json").write_text(
        json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    print(f"Train: {len(X_train)}, production pool: {len(X_pool)}, "
          f"positive share: {y_pool.mean():.3f}")
    print(f"F1(>50K)={f1:.3f}  precision={metrics['precision_positive_pool']:.3f}  "
          f"recall={metrics['recall_positive_pool']:.3f}  ROC-AUC={metrics['roc_auc_pool']:.3f}")
    print(f"Alert threshold (F1 - 0.05): {metrics['alert_f1_threshold']:.3f}")
    print(f"Saved: {model_path} | reports/metrics.json")


if __name__ == "__main__":
    main()
