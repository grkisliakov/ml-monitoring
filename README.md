# Потоковый мониторинг ML-модели на Adult Census

Пайплайн: обучение CatBoost на полном Adult Census → поток из 20
производственных батчей с нарастающим дрифтом → Evidently → fairness
по sex по батчам → streaming-exporter в Prometheus (Grafana, алерты).

Требуется Python 3.11 и Docker. Команды запуска и результаты появятся
по мере готовности этапов в `src/`.
