# Эксперименты на CERT model-ready v2 Stage 2

## Поддерживаемые алгоритмы

- scripts/run_classical_baselines.py: Isolation Forest, LOF novelty, One-Class SVM (RBF), Elliptic Envelope.
- scripts/run_mkmad_inspired.py: sparse-anchor MKMAD-inspired fuzzy-rough prototype с T-нормами minimum, product и Lukasiewicz.

Stage 2 поддерживает окна 1h, 4h и 1d. По умолчанию запускается 1d, чтобы первый эксперимент оставался вычислительно умеренным.

## Запуск

    uv run python scripts/run_classical_baselines.py --windows 1d --seeds 17 42 2025
    uv run python scripts/run_classical_baselines.py --windows 1h 4h 1d --seeds 17 42 2025
    uv run python scripts/run_mkmad_inspired.py --windows 1d --seeds 17 42 2025

Smoke test:

    uv run python scripts/run_classical_baselines.py --windows 1d --feature-sets multimodal_no_ldap device --models isolation_forest --seeds 42

Оба runner по умолчанию читают data/processed/cert_r4.2/model_ready_v2_stage2/. Путь меняется через --model-ready-dir. Результаты сохраняются в results/cert_r4.2/classical_baselines_v2/ и results/cert_r4.2/mkmad_inspired_v2/.

## Формат данных и метки

Признаки расположены в splits/{1h,4h,1d}_{train,validation,test}.parquet. Метки лежат отдельно в labels/window_labels_{window}.parquet и присоединяются по window_id с проверкой one-to-one. Идентификаторы, временные поля, split и метки не попадают в X.

Для --targets observable_label incident_label второй target автоматически сопоставляется с колонкой incident_overlap Stage 2. observable_label означает наличие точно сопоставленного observable-события; incident_overlap — пересечение окна с интервалом инцидента. Это разные задачи. Нулевая observable_label не является подтверждённой нормой: разметка неполная.

## Feature sets

- multimodal_no_ldap / multimodal: все 85 числовых признаков Stage 2.
- shared: общие временные, интенсивностные, межмодальные и общие исторические признаки.
- logon, device, http, email, file: признаки соответствующей модальности, включая её history-признаки.

Например, history_logon_events_* относится к logon, а history_total_events_* остаётся shared. В Stage 2 нет LDAP-категориальных признаков. Импутация, missingness indicators и стандартизация обучаются только на train отдельно для каждого окна и feature set.

## Сопоставимость и ограничения

1. Stage 1 user-day сопоставим только с Stage 2 1d. Для сравнения фиксируйте окно, target, split, feature set, seed, алгоритм и параметры.
2. Не выбирайте конфигурацию по test. Основная метрика — AP; ROC-AUC вспомогательная. Top-k — отдельная диагностика фиксированного бюджета алертов.
3. Обучение unsupervised: y_train не передаётся в fit. Train может содержать аномалии и размеченные положительные окна.
4. LOF, One-Class SVM и Elliptic Envelope используют детерминированную ограниченную подвыборку train; Isolation Forest использует весь train.
5. MKMAD-inspired — приближённая реализация, а не точное воспроизведение MKMAD. Каждый modality block масштабируется отдельно; shared-блок по умолчанию не включён.
6. Запуск 1h существенно тяжелее 1d. Сначала выполните smoke-run на 1d, затем расширяйте эксперимент. Результаты разных окон нельзя объединять без указания гранулярности.
7. Персональная история использует только предшествующие активные окна, включая ранее прошедшие validation/test окна в последовательном режиме. Это causal online scoring, но не frozen train-only baseline; чувствительность к этому выбору следует оценить отдельно.

Каждый runner сохраняет CSV summary и JSON manifest с окном, конфигурацией, seed, версиями библиотек, git revision, параметрами, метриками и ошибками.
