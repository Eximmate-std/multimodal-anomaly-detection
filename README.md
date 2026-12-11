# Multimodal Anomaly Detection

Исследовательский проект магистерской диссертации ВМК МГУ: **мультимодальное обнаружение аномалий в пользовательской активности и системных логах без глубокого обучения**.

Основной фокус — исследование методов UEBA (User and Entity Behavior Analytics), объединение нескольких источников событий и сравнение классических методов машинного обучения, ядерных подходов и моделей на основе нечётких правил.

## Результаты экспериментов

- [HTML-отчёт с графиками и объяснением методов](reports/thesis/index.html). Откройте скачанный файл в браузере.
- [Отчёты и агрегированные метрики](reports/thesis/README.md) для CERT r4.2, LANL и шести табличных эталонов.
- [Сценарии и команды воспроизведения](research/thesis/README.md).

## Исследовательские направления

- Представление событий и построение признаков для разных источников телеметрии.
- Согласование событий по пользователям и времени.
- Одномодальные и мультимодальные базовые модели.
- Слияние признаков, оценок и решений (early-, score- и decision-level fusion).
- Ядерные методы и методы, основанные на нечётких правилах.
- Оценка качества обнаружения редких и поведенческих аномалий.

## Данные

На начальном этапе рассматриваются CERT Insider Threat Test Dataset и LANL Comprehensive, Multi-Source Cyber-Security Events. Перед использованием конкретной версии набора данных необходимо зафиксировать источник, версию, условия доступа, лицензию/условия использования и контрольную сумму исходных файлов.

**Сырые данные не коммитятся в Git.** Размещайте их локально в `data/raw/`. В репозитории хранятся только код, конфигурации, документация и небольшие обезличенные артефакты, если их распространение разрешено.

Подробнее: [docs/DATASETS.md](docs/DATASETS.md).

## Быстрый старт

Требуется Python 3.12 и [uv](https://docs.astral.sh/uv/).

```powershell
uv sync --all-groups
uv run pytest
uv run ruff check .
```

Для JupyterLab:

```powershell
uv sync --all-groups --extra notebooks
uv run jupyter lab
```

После изменения зависимостей обновляйте и коммитьте `uv.lock`:

```powershell
uv lock
uv sync --all-groups
```

## Подготовка экспериментальных выборок CERT

После выполнения `scripts/prepare_cert_for_models.py` загрузка готовых разбиений выполняется через единый API:

```python
from mad.data import load_experiment_splits, prepare_matrices

data = load_experiment_splits(
    "data/processed/cert_r4.2/model_ready",
    target="observable_label",
    feature_set="multimodal",
)
matrices = prepare_matrices(data)  # preprocessing fit только на train

X_train = matrices.X["train"]
X_validation = matrices.X["validation"]
X_test = matrices.X["test"]
y_validation = matrices.y["validation"]
y_test = matrices.y["test"]
```

Доступны `multimodal`, `multimodal_no_ldap`, `shared` и отдельные feature sets `logon`, `device`, `http`, `email`, `file`. Для второй задачи загрузите данные с `target="incident_label"`. Метки не входят в матрицы признаков. Для unsupervised обучения не передавайте `y_train` в `fit`; нулевая метка не означает подтверждённую нормальность.

Подробные семантика разметки CERT, ограничения temporal split, правила против leakage и метрики описаны в [протоколе экспериментов](docs/EXPERIMENT_PROTOCOL.md).


## Подготовка CERT model-ready v2

После подготовки Stage 1 запустите Stage 2 для построения поведенческих,
novelty-, временных и межмодальных признаков:

```powershell
uv run python scripts/prepare_cert_v2_stage2.py `
    --memory-limit 8GB `
    --threads 4
```

Stage 2 использует уже созданный Parquet событий и каталог
`model_ready_v2`, не перечитывает исходный 14 GB HTTP CSV и сохраняет
результат отдельно в `model_ready_v2_stage2`. Описание признаков, разбиений
и ограничений: [docs/CERT_MODEL_READY_V2_STAGE2.md](docs/CERT_MODEL_READY_V2_STAGE2.md).

## Классические baseline-эксперименты CERT

После подготовки `data/processed/cert_r4.2/model_ready_v2_stage2` запустите
unsupervised-модели на Stage 2:

```powershell
uv run python scripts/run_classical_baselines.py --windows 1d --seeds 17 42 2025
```

Для всех временных масштабов используйте `--windows 1h 4h 1d`.
Для MKMAD-inspired fusion:

```powershell
uv run python scripts/run_mkmad_inspired.py --windows 1d --seeds 17 42 2025
```

Скрипт сравнивает Isolation Forest, LOF, One-Class SVM и Elliptic Envelope
на мультимодальных и отдельных модальных признаках. Для обеих задач можно
запустить `--targets observable_label incident_label`; несколько seed задаются
через `--seeds 17 42 2025`. Результаты и полный манифест сохраняются в
`results/cert_r4.2/classical_baselines_v2/`.

Подробности алгоритмов, ограничений вычислительной сложности и метрик:
[docs/CERT_V2_EXPERIMENTS.md](docs/CERT_V2_EXPERIMENTS.md).

## Структура проекта

```text
.
├── .github/workflows/ci.yml
├── configs/                 # Конфигурации экспериментов
├── data/
│   ├── raw/                 # Исходные данные (не в Git)
│   ├── interim/             # Промежуточные данные (не в Git)
│   └── processed/           # Подготовленные данные (не в Git)
├── docs/                    # Протоколы и исследовательские заметки
├── notebooks/               # Исследовательский анализ
├── reports/                 # Отчёты и агрегированные метрики
├── research/                # Независимые исследовательские сценарии
├── results/                 # Результаты экспериментов (не в Git)
├── src/mad/
│   ├── data/                # Загрузка и подготовка данных
│   ├── features/            # Построение признаков и модальностей
│   ├── models/              # Детекторы и методы слияния
│   └── evaluation/          # Метрики и протоколы оценки
└── tests/                   # Автоматические тесты
```

## Принципы экспериментальной работы

1. Каждый эксперимент должен иметь конфигурацию, идентификатор, фиксированные параметры и описание версии данных.
2. Разделение train/validation/test должно исключать утечку информации из будущего; для UEBA отдельно проверяется сценарий разделения по времени и по пользователям.
3. Преобразования, нормализация, отбор признаков и настройка порогов обучаются только на соответствующей обучающей/валидационной части.
4. Сравнение проводится с одномодальными базовыми моделями и простыми стратегиями слияния.
5. Помимо ROC-AUC следует оценивать PR-AUC, полноту при фиксированном FPR и/или бюджет алертов; accuracy не используется как единственная метрика.
6. Результаты должны быть воспроизводимы: фиксируются версии библиотек, seed, конфигурация, временные границы и состав выборок.

Подробный протокол: [docs/EXPERIMENT_PROTOCOL.md](docs/EXPERIMENT_PROTOCOL.md).

## Разработка

```powershell
uv run ruff check .
uv run ruff format --check .
uv run pytest
```

Исправление форматирования:

```powershell
uv run ruff format .
```

## Научная добросовестность

Не добавляйте фиктивные результаты, ссылки или метаданные наборов данных. Для каждой научной публикации сохраняйте проверяемые библиографические сведения и DOI/официальную ссылку. Все экспериментальные выводы должны опираться на сохранённые результаты и описанный протокол.
