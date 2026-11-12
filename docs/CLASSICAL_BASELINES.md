# Классические baseline-алгоритмы CERT

## Назначение

Скрипт `scripts/run_classical_baselines.py` запускает первые классические
unsupervised-детекторы на подготовленных CERT r4.2 user-day выборках:

- Isolation Forest;
- Local Outlier Factor (LOF) в режиме novelty detection;
- One-Class SVM с RBF-ядром;
- Elliptic Envelope (робастная ковариационная модель).

По умолчанию сравниваются мультимодальный набор без LDAP, общие признаки и
пять отдельных модальностей: logon, device, HTTP, email и file. Для строгой
сопоставимости используются одни и те же временные train/validation/test
разбиения.

## Запуск

Из корня репозитория в PowerShell:

```powershell
uv run python scripts/run_classical_baselines.py
```

Обе целевые задачи можно запустить в одном эксперименте:

```powershell
uv run python scripts/run_classical_baselines.py --targets observable_label incident_label
```

Повторение экспериментов с несколькими seed:

```powershell
uv run python scripts/run_classical_baselines.py --seeds 17 42 2025
```

Быстрый smoke-run одного алгоритма и одной модальности:

```powershell
uv run python scripts/run_classical_baselines.py --models isolation_forest --feature-sets multimodal_no_ldap
```

Пути и ограничения обучающих подвыборок настраиваются аргументами
`--model-ready-dir`, `--output-dir`, `--lof-max-train-rows`,
`--svm-max-train-rows`, `--elliptic-max-train-rows`. Доступные параметры:

```powershell
uv run python scripts/run_classical_baselines.py --help
```

## Принципиальные детали методики

1. Модели обучаются без передачи `y_train`. В обучающей части могут присутствовать
   неразмеченные аномалии и известные положительные user-day: это contaminated
   unsupervised setting, а не обучение на гарантированно чистой норме.
2. LDAP-категории исключены из первого baseline-сравнения. Медианная импутация и
   стандартизация числовых признаков обучаются только на train.
3. Isolation Forest использует весь train. LOF, One-Class SVM и Elliptic Envelope
   используют воспроизводимую случайную подвыборку train с фиксированным seed и
   ограничением размера. Фактический размер записывается в манифест.
4. LOF использует `novelty=True`: validation/test оцениваются как новые объекты,
   а не через training-only `negative_outlier_factor_`.
5. Все алгоритмы возвращают anomaly score, где большее значение означает более
   аномальное наблюдение.
6. Порог выбирается по validation так, чтобы помечать верхние 0.5% validation
   оценок. Тот же числовой порог без изменений применяется к test. Дополнительно
   считаются top-k метрики как независимая оценка качества ранжирования.
7. Основная метрика — Average Precision (AP); ROC-AUC вспомогательная. Всегда
   сохраняются prevalence и число положительных объектов. AP случайного ранжирования
   ориентировочно равен prevalence соответствующей части.
8. Если конкретный алгоритм не смог обучиться (например, ковариационная матрица
   вырождена), ошибка сохраняется в manifest/summary, остальные эксперименты
   продолжаются. Такой результат нельзя трактовать как нулевое качество.

## Результаты

В `results/cert_r4.2/classical_baselines/` сохраняются:

- `classical_baselines_summary.csv` — плоская таблица для анализа и графиков;
- `classical_baselines_manifest.json` — параметры, версии библиотек, git revision,
  метрики validation/test, ошибки и размеры фактически использованных выборок.

Каталог результатов локальный и не должен коммититься вместе с исходными данными.

## Ограничения интерпретации

- 66 observable-positive user-day в текущем temporal test делают оценку AP
  вариативной; близкие значения нельзя объявлять статистически различными без
  доверительных интервалов.
- Строки одного пользователя зависимы во времени. Обычные row-wise доверительные
  интервалы здесь некорректны; дальнейший анализ должен использовать кластерный
  bootstrap по пользователям и/или инцидентам.
- Основной temporal split содержит инциденты, пересекающие временные границы.
  Это реалистичная временная оценка, но не incident-group-independent test.
- Одномодальные модели обучаются только на признаках своей модальности; сравнение
  с мультимодальной моделью измеряет не только алгоритм, но и доступную информацию.
- Параметры алгоритмов на первом этапе фиксированы. Подбор по validation и
  отдельные sensitivity-анализы следует проводить следующим этапом, не используя
  test для выбора конфигурации.
