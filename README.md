# Потоковый мониторинг ML-модели на Adult Census

Мониторинг модели классификации дохода (`>50K`) в потоковом режиме:
модель CatBoost обучается на полном Adult Census (48 842 строки), затем
production-поток из 20 последовательных батчей с нарастающим дрифтом
проходит через Evidently-проверку, per-batch расчёт качества и fairness
по sex, а streaming-exporter отдаёт метрики в Prometheus циклически —
алерты срабатывают по мере прохождения дрифтовой фазы потока.

| Шаг | Реализация |
|---|---|
| Датасет | `fetch_openml("adult", version=2)` — `src/common.py` |
| Модель | CatBoost, positive class = `>50K` — `src/01_train.py` |
| Поток и дрифт | 20 батчей × ~488, ramp с батча 10: age +5, flip до 30% — `src/02_make_batches.py` |
| Evidently | пул чистых батчей vs пул финальных, HTML + JSON — `src/03_check_drift.py` |
| Fairness | DPD/EOD по sex на каждый батч и на пулы — `src/04_batch_metrics.py` |
| Prometheus | streaming-exporter + Grafana + Alertmanager — `src/05_exporter.py`, `docker-compose.yml` |

## Быстрый старт

Требуется Python 3.11 и Docker.

```bash
python3.11 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

python src/01_train.py          # модель + reports/metrics.json
python src/02_make_batches.py   # 20 батчей + reports/batches_summary.json
python src/03_check_drift.py    # Evidently: reports/drift_report.html, drift_results.json
python src/04_batch_metrics.py  # per-batch метрики: reports/batch_metrics.json

docker compose up -d --build    # exporter + Prometheus + Grafana + Alertmanager
```

Порты (хост → контейнер): Prometheus http://localhost:9090,
Grafana http://localhost:3001 (admin / admin, демо-доступ),
Alertmanager http://localhost:9093, exporter http://localhost:8001/metrics.
Exporter проходит поток из 20 батчей каждые 10 секунд (цикл 200 секунд);
алерты активируются на дрифтовой фазе цикла — примерно через 2–3 минуты
после запуска, и снова после каждого перезапуска цикла.

## Результаты

Модель (production pool, 9 769 строк, порог 0.5): F1(>50K) = **0.717**,
precision = 0.795, recall = 0.652, ROC-AUC = 0.930. Порог алерта
`LowF1` = baseline − 0.05 = **0.667**.

Поток: батчи 1–9 чистые (positives ~24%, средний age ~38.4);
с батча 10 дрифт нарастает линейно до максимума на 20-м (age +5 лет,
positives 47.1%, всего flipped 667 строк). Скользящий F1 (окно 3)
пересекает порог алерта на **батче 13**, к 20-му батчу rolling3 = 0.526.

Evidently (пул батчей 1–9, n=4 401, против пула батчей 18–20, n=1 464):
значимый дрифт ровно в двух колонках — `age` (Wasserstein normed = 0.349)
и `target_high_income` (Jensen-Shannon = 0.157), при пороге эффекта 0.1.
Остальные 12 колонок — дистанции 0.007–0.076 (сэмплинг-шум между разными
строками пулов). Доля дрейфовавших колонок 2/14 = 0.143, поэтому общий
`dataset_drift=false`: дрифт локализованный, и алерт `DriftDetected`
срабатывает по сдвигу age в потоке, а не по доле колонок.
На больших выборках Evidently использует дистанции эффекта вместо
p-value: p-value при n≈6000 флагнули бы и тривиальные различия
неизменённых колонок.

Fairness по sex (DPD — разница долей предсказанных >50K, EOD — разница
TPR среди фактических >50K):

| Пул | DPD | EOD | TPR male | TPR female | F1 male | F1 female |
|---|---|---|---|---|---|---|
| clean (батчи 1–9) | 0.176 | 0.083 | 0.650 | 0.567 | 0.702 | 0.662 |
| drift (батчи 18–20) | 0.171 | 0.253 | 0.453 | 0.200 | 0.594 | 0.323 |

DPD высок уже на чистом потоке (0.176): он отражает базовые ставки
Adult (фактически >50K: мужчины ~30%, женщины ~11%), а не деградацию
модели. EOD на чистом потоке в допуске (0.083), на дрифте — нарушение
(0.253): TPR женщин обвалился до 0.200 против 0.453 у мужчин.

## Алерты

| Правило | Условие | `for` | Поведение в потоке |
|---|---|---|---|
| `LowF1` | `model_f1_rolling3 < model_alert_f1_threshold` | 30s | firing с ~батча 13 до конца цикла |
| `DriftDetected` | `age_shift_years >= 2` | 30s | firing с ~батча 13 до конца цикла |
| `FairnessBreach` | `fairness_eod_rolling3 > fairness_eod_alert_threshold` (0.20) | 30s | firing с ~батча 12 до конца цикла |

Порог fairness 0.20, а не 0.10: на чистых батчах rolling-EOD имеет
шумовой пол ~0.11 (фактических positives у женщин в батче ~35 строк),
порог 0.10 горел бы и без дрифта. Правила — `prometheus/alerts.yml`,
приёмник Alertmanager `web-ui` (наблюдение в UI, без внешних интеграций).

## Скриншоты

![Evidently: дрифт age и target](docs/screenshots/01_evidently_drift_report.png)

![Grafana: траектории потока](docs/screenshots/04_grafana_dashboard.png)

![Prometheus: firing-алерты](docs/screenshots/02_prometheus_alerts.png)

![Alertmanager: активные алерты](docs/screenshots/03_alertmanager.png)

## Структура

```
src/          01_train.py 02_make_batches.py 03_check_drift.py 04_batch_metrics.py 05_exporter.py
              common.py (загрузка Adult v2, сплит, нормализация)
reports/      metrics.json batches_summary.json drift_results.json batch_metrics.json drift_report.html
prometheus/   prometheus.yml alerts.yml
grafana/      provisioning/ dashboards/dashboard.json
alertmanager/ alertmanager.yml
exporter/     Dockerfile (prometheus_client + JSON-отчёты)
docs/screenshots/
```

Локально и не в git: `.venv/`, `data/`, `models/` (воспроизводимы скриптами).

## Ограничения

- Дрифт синтетический (ramp по age и доле positives), поток циклический:
  exporter проходит те же 20 батчей по кругу для демонстрации.
- `fnlwgt` исключён из признаков: это вес сэмпла Census, не характеристика
  человека. Пропуски (`?` в исходных данных) закодированы категорией `Unknown`.
- Версия 2 OpenML обязательна: в версии 1 числовые признаки закодированы
  категориями (age кодами 0–4), дрифт в годах на ней не построить.
- Exporter считает rolling-метрики по предрассчитанным per-batch значениям;
  в боевой системе предсказания и метрики считались бы по живому трафику.
- Демо-доступ Grafana — только для локального запуска.
