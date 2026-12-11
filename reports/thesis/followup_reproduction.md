# Техническое приложение к заданию руководителя

[Краткий отчёт простыми словами](otchet_rukovoditel_prosto.md) · [Предыдущий отчёт пилота](pilot.md) · [Манифест первого этапа](metrics/run_manifest.json).

## Источники и окружение

- Репозиторий проекта `Eximmate-std/multimodal-anomaly-detection`, исходный HEAD `bd615b6`. Используется локальная `.venv` проекта. Python 3.12.3, NumPy 2.5.4, pandas 3.1.1, SciPy 1.18.1, scikit-learn 1.9.1, PyArrow 26.0.1, PyTorch 2.15.0+cpu.
- CERT r4.2, `data/processed/cert_r4.2/model_ready_v2_stage2`. Разбиения Stage 2 сохраняют хронологию Stage 1. Идентификаторы окон присоединяются к отдельному файлу меток с проверкой однозначности. Модели используют `observable_label` только после выставления баллов.
- MFIOD использован с commit `73902751b8e0108fd88d7e348e4f7ddd4717c994`. Для расчёта P(t) дополнительно сохранён порядок равных баллов исходной авторской команды. Данные сверены с MAT из BELLoney, commit `209fbdba90ffbd3aa9b20de6944aaa543e012a7c`; для шести вариантов порядок строк и метки совпали, различия числовых значений не превышали 3×10⁻⁸. [Исходники MFIOD](https://github.com/ChenBaiyang/MFIOD) · [BELLoney](https://github.com/BELLoney/Outlier-detection).
- Плотный MKMAD вычисляет опубликованные (8)–(9), (16), (33)–(37). Исходный код проекта MKMAD-inspired сохранён отдельно. Ускоренная реализация бенчмарка сохраняет операции максимума и минимума из статьи и тестируется против плотной реализации. В прямом вычислении приближений три индекса дают кубическую сложность по числу объектов. Поэтому хронологический MKMAD считает формулу на множестве «фиксированный train-эталон + одно оцениваемое окно» и масштабирует признаки по train. Это отдельно обозначенная адаптация протокола. [MKMAD](https://doi.org/10.1016/j.inffus.2026.104798).

## Метрики и временная проверка

- AP и ROC-AUC считаются по score. Precision@k использует бюджет 0,5% текущей выборки с округлением вверх. P(t) соответствует precision при числе проверяемых окон, равном известному числу положительных. При равном score порядок технически определяется последовательностью входа. Для временного повтора это время начала и идентификатор окна. Авторская команда MFIOD сохраняет собственную сортировку P(t). В пороговой оценке все баллы на границе считаются тревогами.
- Порог штатного test получен из validation без меток. В отдельной помесячной проверке порог каждого месяца рассчитан по предыдущим 60 календарным дням с тем же бюджетом, после разогрева 90 дней с начала наблюдений. Апрельские и другие пограничные инциденты учитываются только по окнам того месяца, когда появилось первое доступное размеченное окно. Поздние продолжения исключены из предъявляемой оценки и не превращаются в отрицательные метки. На 1d оценены 244 914 окон, включая 486 размеченных, на 4h — 843 019, включая 1 076 размеченных. В каждом масштабе 70 новых инцидентов. Метки использовались для определения оцениваемого множества после расчёта баллов и порогов.
- У пользователя может быть несколько окон и инцидентов. CSV отдельно содержит долю обнаруженных окон, уникальных размеченных пользователей и инцидентов. Тревоги на окнах без метки служат мерой нагрузки аналитика при неполной разметке.
- Персональный профиль Stage 2 использует 30 предыдущих активных окон. Контроль с замороженным профилем использует среднее и стандартное отклонение из train. При менее чем пяти пользовательских окнах используется общая статистика train. Для первых состояний EMA в train использован имеющийся причинный score Stage 2. Новый сезонный профиль 4h использует `log1p` счётчика, до 30 прошлых сопоставимых окон, минимум пять наблюдений и нижнюю границу стандартного отклонения 0,1. Сравнение проводится по времени начала на часах исходного CERT. EMA одинаково весит предыдущее активное окно вне зависимости от календарного разрыва. Параметр α=0,25 сохранён из пилота.
- Попарная задержка рассчитана между первыми сработавшими размеченными окнами для одних и тех же инцидентов. Для одного метода это разность между концом окна тревоги и началом первого доступного размеченного окна. Попарная разность устраняет общую точку отсчёта. Ненайденные случаи учитываются отдельно.
- Выбор сценариев основан на предыдущей работе на CERT r4.2. Помесячный replay защищает от использования будущих баллов при калибровке и разделяет инциденты по первому появлению. Он остаётся повторным анализом того же набора. Это в том числе ограничивает перенос выводов на внешние данные.

## Команды повторного запуска

Из корня репозитория в PowerShell. Используйте новые имена файлов для повторных прогонов.

```powershell
$repo = (Get-Location).Path
$python = "$repo/.venv/Scripts/python.exe"
$cert = "$repo/data/processed/cert_r4.2/model_ready_v2_stage2"
$env:PYTHONPATH = "$repo/src;$PWD/research/thesis;$PWD/work/MFIOD;$PWD/work/torch"
$env:OMP_NUM_THREADS = '2'
$env:MKL_NUM_THREADS = '2'
$env:PYTHONDONTWRITEBYTECODE = '1'

& $python research/thesis/thesis_pilot.py --benchmarks work/MFIOD/data --output work/inspired_3.csv
& $python research/thesis/inspired_followup_benchmarks.py --npz work/MFIOD/data --mat work/mat --output work/inspired_extra3.csv

g++ -std=c++17 -O3 -march=native -static -shared research/thesis/mkmad_followup_engine.cpp -o work/mkmad_followup_engine.dll
& $python research/thesis/mkmad_followup_benchmarks.py --data work/MFIOD/data --engine work/mkmad_followup_engine.dll --include-columns --output work/mkmad_grid.csv
& $python research/thesis/mkmad_followup_benchmarks.py --data work/MFIOD/data --engine work/mkmad_followup_engine.dll --include-columns --datasets diabetes_tested_positive_26_variant1 heart270_2_16_variant1 lymphography --output work/mkmad_grid_extra.csv

& $python research/thesis/mfiod_followup_cert.py --cert $cert --protocol chronological --sample-count 64 --seeds 42 17 2025 --output work/mfiod_counts.csv
& $python research/thesis/mfiod_followup_cert.py --cert $cert --protocol chronological --profile personal --sample-count 64 --seeds 42 17 2025 --output work/mfiod_personal.csv
& $python research/thesis/mfiod_followup_cert.py --cert $cert --protocol retrospective --sample-count 1024 --seeds 42 17 --output work/mfiod_retro.csv
& $python research/thesis/mkmad_cert_followup.py --cert $cert --output work/mkmad_64.csv
& $python research/thesis/mkmad_cert_followup.py --cert $cert --reference-rows 128 --output work/mkmad_128.csv
& $python research/thesis/temporal_followup.py --cert $cert --window 1d --output work/temporal_1d.csv --paired-output work/paired_1d.csv
& $python research/thesis/temporal_followup.py --cert $cert --window 4h --output work/temporal_4h.csv --paired-output work/paired_4h.csv
```

Команды запуска авторского MFIOD для таблицы, установка зависимостей и первоначальная хронологическая адаптация описаны в [первом отчёте](pilot.md). По каждому дополнительному бенчмарку исходный MAT лежит в `work/mat`; относительные пути в BELLoney — `Mixed/trandata/heart270_2_16_variant1.mat`, `Nominal/trandata/lymphography.mat` и `Numerical/trandata/diabetes_tested_positive_26_variant1.mat`. Бинарники, установленные пакеты и исходные данные в репозиторий проекта не перенесены.

## Проверка и дополнительные таблицы

На исходном проекте вместе с тестами обоих этапов прошли **57 тестов**. Результаты экспериментов хранятся в агрегированном виде. В предыдущей ветке не изменены отслеживаемые файлы.

[Подробная сверка MKMAD и MFIOD с таблицами статей](benchmark_followup_README.md) · [MFIOD с единым precision@k, основные эталоны](metrics/benchmark_followup_mfiod.csv) · [дополнительные эталоны](metrics/benchmark_followup_mfiod_extra.csv) · [атрибуция режимов MFIOD на CERT](mfiod_followup_notes.md) · [MKMAD с эталоном 128](metrics/mkmad_cert_followup_reference128.csv).
