# Воспроизведение экспериментов магистерской работы

Сценарии в этой папке дополняют основной пакет `mad`. Сводки выполненных запусков находятся в [reports/thesis](../../reports/thesis/README.md).

## Подготовка

Выполняйте команды из корня репозитория. Базовое окружение проекта — Python 3.12 и uv. Для MFIOD использована авторская реализация с закреплённой ревизией. Для теста ускоренного плотного MKMAD дополнительно требуется C++17-компилятор.

```powershell
uv sync --all-groups
New-Item work -ItemType Directory -Force | Out-Null
git clone https://github.com/ChenBaiyang/MFIOD.git work/MFIOD
git -C work/MFIOD checkout --detach 73902751b8e0108fd88d7e348e4f7ddd4717c994
py -3.12 -m pip install --target work/torch --index-url https://download.pytorch.org/whl/cpu 'torch==2.15.0+cpu'
$env:PYTHONPATH = "$PWD;$PWD/src;$PWD/research/thesis;$PWD/work/MFIOD;$PWD/work/torch"
$env:OMP_NUM_THREADS = '2'
$env:MKL_NUM_THREADS = '2'
$python = "$PWD/.venv/Scripts/python.exe"
```

Эталонные NPZ лежат в `work/MFIOD/data`. Сверка с первичными MAT, идентификаторы вариантов и команды бенчмарков описаны в [заметке по эталонным таблицам](../../reports/thesis/feature_benchmark_notes.md).

Для журналов нужны локальные данные. CERT использует `data/processed/cert_r4.2/model_ready_v2_stage2`, LANL использует локальный срез в `data/raw/lanl/pilot`. [Подготовка CERT](../../docs/CERT_MODEL_READY_V2_STAGE2.md) · [Состав и разбиение среза LANL](../../reports/thesis/feature_lanl_notes.md).

## Примеры запуска

```powershell
$cert = 'data/processed/cert_r4.2/model_ready_v2_stage2'
& $python research/thesis/feature_cert_walkforward.py --cert $cert --output work/cert_base.csv
& $python research/thesis/feature_cert_walkforward.py --cert $cert --web-only --output work/cert_web.csv
& $python research/thesis/feature_cert_summary.py --folds work/cert_base.csv work/cert_web.csv --output work/cert_summary.csv --choices work/cert_choices.csv
```

[Точные команды всех этапов и объяснение метрик](../../reports/thesis/followup_reproduction.md). Для новых запусков используйте свободные имена файлов внутри `work/`. Каталог с исходными и подготовленными журналами не требуется для модульных тестов.

## Проверки

```powershell
g++ -std=c++17 -O3 -march=native -static -shared research/thesis/mkmad_followup_engine.cpp -o work/mkmad_test.dll
$env:MKMAD_TEST_ENGINE = (Resolve-Path work/mkmad_test.dll).Path
$supplemental = Get-ChildItem research/thesis -Filter '*.py' -File |
    Where-Object { $_.Name -match '^test_.*[.]py$|_tests?[.]py$' } |
    ForEach-Object FullName
& $python -m pytest -p no:cacheprovider -q tests $supplemental
```

Без `MKMAD_TEST_ENGINE` проверка нативной реализации пропускается. Для Linux используйте разделитель `:` в `PYTHONPATH`, интерпретатор `.venv/bin/python` и компилируйте библиотеку с `-fPIC -shared` вместо `-static -shared`.
