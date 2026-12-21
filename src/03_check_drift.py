"""Этап 3: проверка дрифта Evidently на пулах батчей потока.

reference — пул чистых батчей 1-9 (~4.4k строк, дрифта нет);
current   — пул финальных батчей 18-20 (~1.5k строк, дрифт максимален:
age +5, доля positives ~47%).

Пулы (а не одиночные батчи по ~488 строк) нужны, чтобы статистические
тесты Evidently не тонули в сэмплинг-шуме одного батча.

Артефакты: reports/drift_report.html, reports/drift_results.json.
Интерпретация dataset_drift — по доле дрейфовавших колонок (порог 0.5):
при локализованном дрифте главный результат — per-column drift.

Запуск:  python src/03_check_drift.py
"""

import json
from pathlib import Path

import pandas as pd
from evidently import Report
from evidently.presets import DataDriftPreset

import evidently

from common import TARGET_COL, TARGET_COL_RAW

ROOT = Path(__file__).resolve().parent.parent
REFERENCE_BATCHES = range(1, 10)   # 1..9
DRIFT_BATCHES = (18, 19, 20)
DRIFT_SHARE_THRESHOLD = 0.5


def load_pool(batch_numbers) -> pd.DataFrame:
    frames = [
        pd.read_csv(ROOT / "data" / "batches" / f"batch_{n:02d}.csv")
        for n in batch_numbers
    ]
    pooled = pd.concat(frames, ignore_index=True)
    # Колонка class дублирует target_high_income — оставляем одну.
    return pooled.drop(columns=[TARGET_COL_RAW])


def parse_summary(data: dict, n_reference: int, n_current: int) -> dict:
    columns = []
    for metric in data["metrics"]:
        if not metric["metric_name"].startswith("ValueDrift"):
            continue
        cfg = metric["config"]
        score = float(metric["value"])
        method = cfg.get("method") or ""
        threshold = float(cfg.get("threshold", 0.05))
        # Evidently на больших выборках использует дистанции эффекта
        # (Wasserstein/Jensen-Shannon, drift при score > threshold),
        # а на малых — p-value тестов (drift при p < threshold).
        drift_detected = score < threshold if "p_value" in method else score > threshold
        columns.append(
            {
                "column": cfg["column"],
                "method": cfg.get("method"),
                "score": score,
                "threshold": cfg.get("threshold"),
                "drift_detected": drift_detected,
            }
        )
    drifted = [c for c in columns if c["drift_detected"]]
    share = len(drifted) / len(columns) if columns else 0.0
    return {
        "evidently_version": evidently.__version__,
        "n_reference": n_reference,
        "n_current": n_current,
        "reference_batches": list(REFERENCE_BATCHES),
        "drift_batches": list(DRIFT_BATCHES),
        "drift_share_threshold": DRIFT_SHARE_THRESHOLD,
        "n_columns_checked": len(columns),
        "n_drifted_columns": len(drifted),
        "drift_share": share,
        "dataset_drift": share > DRIFT_SHARE_THRESHOLD,
        "drifted_columns": drifted,
        "all_columns": columns,
    }


def main() -> None:
    reference = load_pool(REFERENCE_BATCHES)
    current = load_pool(DRIFT_BATCHES)

    report = Report(metrics=[DataDriftPreset(drift_share=DRIFT_SHARE_THRESHOLD)])
    snapshot = report.run(current_data=current, reference_data=reference)

    reports_dir = ROOT / "reports"
    reports_dir.mkdir(exist_ok=True)
    # NB: evidently save_* требует str-путь, с Path-объектом молча не пишет.
    snapshot.save_html(str(reports_dir / "drift_report.html"))
    summary = parse_summary(snapshot.dict(), len(reference), len(current))

    (reports_dir / "drift_results.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    print(f"Reference pool: {len(reference)} rows, current pool: {len(current)} rows")
    print(f"Columns checked: {summary['n_columns_checked']}, drifted: {summary['n_drifted_columns']} "
          f"(share={summary['drift_share']:.3f}, dataset_drift={summary['dataset_drift']})")
    for col in summary["drifted_columns"]:
        print(f"  DRIFT  {col['column']:<25} score={col['score']:.3g}  method={col['method']}")
    print("Saved: reports/drift_report.html, reports/drift_results.json")


if __name__ == "__main__":
    main()
