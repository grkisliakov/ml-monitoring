"""Этап 5: streaming Prometheus exporter поверх per-batch метрик этапа 4.

Exporter циклически проходит 20 батчей потока с периодом
STREAM_INTERVAL_SECONDS (по умолчанию 10 c): каждый тик выставляет
gauge'ы значениями текущего батча, затем переходит к следующему.
Полный цикл — 200 секунд; Prometheus записывает траекторию метрик
и алерты срабатывают по мере прохождения дрифтовой фазы потока.

Rolling EOD считается здесь по истории текущего цикла (окно 3 батча):
на чистом потоке его шумовой пол ~0.11, на дрифте значения устойчиво
выше 0.20, поэтому порог алерта FairnessBreach — 0.20
(см. prometheus/alerts.yml).

Запуск:  python src/05_exporter.py
В Docker: сервис exporter в docker-compose.yml
"""

import json
import os
import time
from pathlib import Path

from prometheus_client import Gauge, start_http_server

ROOT = Path(__file__).resolve().parent.parent
REPORTS = ROOT / "reports"
INTERVAL_SECONDS = float(os.environ.get("STREAM_INTERVAL_SECONDS", "10"))

FAIRNESS_EOD_ALERT_THRESHOLD = 0.20

model_f1_score = Gauge("model_f1_score", "F1 (positive) текущего батча")
model_f1_rolling3 = Gauge("model_f1_rolling3", "Rolling F1 за 3 батча (алерт LowF1)")
model_f1_baseline = Gauge("model_f1_baseline", "F1 на production pool до дрифта")
model_alert_threshold = Gauge("model_alert_f1_threshold", "Порог алерта LowF1")
batch_index = Gauge("batch_index", "Номер текущего батча в потоке (1..20)")
drift_strength_gauge = Gauge("drift_strength", "Сила дрейфа текущего батча (0..1)")
age_shift_years = Gauge("age_shift_years", "Сдвиг age текущего батча в годах")
age_mean = Gauge("age_mean", "Средний age текущего батча")
positive_share = Gauge("positive_share_current", "Фактическая доля positives в батче")
fairness_dpd = Gauge("fairness_dpd", "DPD по sex текущего батча")
fairness_eod = Gauge("fairness_eod", "EOD по sex текущего батча")
fairness_eod_rolling3 = Gauge("fairness_eod_rolling3", "Rolling EOD за 3 батча (алерт FairnessBreach)")
fairness_eod_threshold = Gauge("fairness_eod_alert_threshold", "Порог алерта FairnessBreach")
model_f1_by_sex = Gauge("model_f1_by_sex", "F1 (positive) по sex текущего батча", ["sex"])
drifted_columns_count = Gauge("drifted_columns_count", "Число колонок со значимым дрифтом (Evidently, пулы)")
drift_share = Gauge("drift_share", "Доля дрейфовавших колонок (Evidently, пулы)")
dataset_drift = Gauge("dataset_drift", "1 если drift_share > 0.5, иначе 0 (Evidently, пулы)")
column_drift = Gauge("column_drift", "1 если по колонке детектирован дрифт (Evidently, пулы)", ["column"])


def load_json(name: str) -> dict:
    return json.loads((REPORTS / name).read_text(encoding="utf-8"))


class Streamer:
    def __init__(self) -> None:
        self.metrics = load_json("metrics.json")
        self.drift_results = load_json("drift_results.json")
        batch_report = load_json("batch_metrics.json")
        self.batches = batch_report["batches"]
        self.alert_threshold = batch_report["alert_f1_threshold"]
        self.summary_by_batch = {
            row["batch"]: row for row in load_json("batches_summary.json")
        }
        self.index = 0
        self.eod_history: list[float] = []

    def set_static(self) -> None:
        model_f1_baseline.set(self.metrics["f1_positive_pool"])
        model_alert_threshold.set(self.alert_threshold)
        fairness_eod_threshold.set(FAIRNESS_EOD_ALERT_THRESHOLD)
        drifted_columns_count.set(self.drift_results["n_drifted_columns"])
        drift_share.set(self.drift_results["drift_share"])
        dataset_drift.set(1.0 if self.drift_results["dataset_drift"] else 0.0)
        for col in self.drift_results["all_columns"]:
            column_drift.labels(column=col["column"]).set(1.0 if col["drift_detected"] else 0.0)

    def advance(self) -> int:
        """Выставить gauge'ы текущим батчем и перейти к следующему. Возвращает номер батча."""
        if self.index >= len(self.batches):
            self.index = 0
            self.eod_history = []
        batch = self.batches[self.index]
        summary = self.summary_by_batch[batch["batch"]]
        self.eod_history.append(batch["equal_opportunity_difference"])

        batch_index.set(batch["batch"])
        drift_strength_gauge.set(summary["strength"])
        age_shift_years.set(batch["age_shift_years"])
        age_mean.set(batch["age_mean"])
        positive_share.set(batch["positive_share"])
        model_f1_score.set(batch["f1_positive"])
        model_f1_rolling3.set(batch["f1_rolling3"])
        fairness_dpd.set(batch["demographic_parity_difference"])
        fairness_eod.set(batch["equal_opportunity_difference"])
        fairness_eod_rolling3.set(sum(self.eod_history[-3:]) / len(self.eod_history[-3:]))
        for sex, values in batch["groups"].items():
            model_f1_by_sex.labels(sex=sex).set(values["f1_positive"])

        current = batch["batch"]
        self.index += 1
        return current


def main() -> None:
    streamer = Streamer()
    streamer.set_static()
    port = int(os.environ.get("EXPORTER_PORT", "8000"))
    start_http_server(port)
    print(f"Streaming exporter on :{port}/metrics, interval={INTERVAL_SECONDS}s", flush=True)
    while True:
        batch_number = streamer.advance()
        print(f"batch {batch_number}/20", flush=True)
        time.sleep(INTERVAL_SECONDS)


if __name__ == "__main__":
    main()
