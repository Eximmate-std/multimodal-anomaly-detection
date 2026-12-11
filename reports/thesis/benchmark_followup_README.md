# Дополнительная проверка MFIOD и MKMAD на шести эталонах

## Что проверили

Для MFIOD запускался неизменённый класс из репозитория автора (`73902751b8e0108fd88d7e348e4f7ddd4717c994`). Настройки радиусов подставлялись из авторского сценария. Обёртка вычисляет общие для проекта ROC-AUC, AP, precision@k и P(t) на тех же оценках. Для precision@k бюджет составляет 0,5% объёма с округлением вверх. Для P(t) бюджет равен числу положительных объектов. Сортировка проекта при равных оценках стабильная, с исходным порядком строк. Отдельная колонка сохраняет P(t) с сортировкой автора.

MKMAD реализован по приложенной статье, уравнениям (8), (9), (16), (33)–(37). Числовые признаки масштабируются по формуле (37), категории сравниваются на совпадение. Изменились только способ расчёта max–min и число потоков. Оптимизированный перебор исключает кандидатов, которые математически уже не могут улучшить найденную границу. Два теста сверяют оценки с прямым плотным расчётом, в том числе при одинаковых объектах и разном числе потоков. В худшем случае кубическая зависимость от размера выборки сохраняется.

Статья рекомендует σ=0,30. Описание поиска задаёт σ от 0,10 до 0,90 с шагом 0,05, а таблица 3 также указывает верхнюю границу 0,95. Проверили весь диапазон и пометили 0,95 отдельно. При разделении по столбцам проверяли фиксированное σ=0,30. Для одного числового или категориального блока слияние пустого множества считаем равным единице. Это отдельное соглашение о группировке. Максимумы сетки вычислены по тому же размеченному эталону и показывают чувствительность результата к настройкам.

## Сводка MKMAD

| Вариант | ROC-AUC статьи | Ближайший или лучший результат локальной проверки | Как считали |
|---|---:|---:|---|
| Hepatitis | 0,999 | 0,998693 | Отдельное ядро для каждого столбца, фиксированное σ=0,30 |
| German | 0,985 | 0,984898 | Два блока по типу признака, σ=0,25 из сетки |
| Cardiotocography | 0,889 | 0,876975 | Две позиционные группы числовых признаков, σ=0,90 из сетки |
| Diabetes | 0,989 | 0,983385 | Две позиционные группы числовых признаков, σ=0,15 из сетки |
| Heart | 0,996 | 0,996250 | Два блока по типу признака, σ=0,25 из сетки |
| Lymphography | 0,996 | 0,995305 | Отдельное ядро для каждого категориального признака |

На Cardiotocography при фиксированном σ=0,30 отдельное ядро для каждого столбца дало 0,851945, две позиционные группы дали 0,817321, а одна числовая группа дала 0,827776. Метод чувствителен к тому, какие столбцы считаются одним источником. Числа Hepatitis, German и Heart совпали с таблицей после округления до трёх знаков. Точная схема группировки для всех бенчмарков и выбранные авторами параметры по отдельным строкам таблицы остаются неизвестными. В просмотренных открытых источниках найден текст статьи и эталоны, а авторская реализация MKMAD не найдена. [Статья MKMAD, таблицы 2–4 и §6.4.5](https://www.sciencedirect.com/science/article/pii/S1566253526006743).

## Воспроизведение

Команды PowerShell запускаются из корня репозитория. Нужны существующий Python из проекта, g++ и локальный checkout неизменённого кода MFIOD. CSV создаются под новыми именами.

```powershell
$repo = (Get-Location).Path
$python = "$repo/.venv/Scripts/python.exe"
$env:PYTHONPATH = "$repo/src;$PWD/work/MFIOD;$PWD/work/torch"
$env:PYTHONDONTWRITEBYTECODE = '1'
$env:OMP_NUM_THREADS = '2'
$env:MKL_NUM_THREADS = '2'
g++ -std=c++17 -O3 -march=native -static -shared research/thesis/mkmad_followup_engine.cpp -o work/mkmad_followup_check.dll
$env:MKMAD_TEST_ENGINE = (Resolve-Path work/mkmad_followup_check.dll).Path
& $python -m pytest -p no:cacheprovider -q research/thesis/mkmad_followup_test.py
$extra = 'diabetes_tested_positive_26_variant1', 'heart270_2_16_variant1', 'lymphography'
& $python research/thesis/mkmad_followup_benchmarks.py --data work/MFIOD/data --engine $env:MKMAD_TEST_ENGINE --output work/mkmad_primary_check.csv --include-columns
& $python research/thesis/mkmad_followup_benchmarks.py --data work/MFIOD/data --engine $env:MKMAD_TEST_ENGINE --output work/mkmad_extra_check.csv --include-columns --datasets $extra
& $python research/thesis/benchmark_followup_mfiod.py --data work/MFIOD/data --output work/mfiod_primary_check.csv
& $python research/thesis/benchmark_followup_mfiod.py --data work/MFIOD/data --output work/mfiod_extra_check.csv --datasets $extra
```

[Перебор MKMAD на трёх основных эталонах](metrics/mkmad_followup_benchmarks.csv) · [на трёх дополнительных](metrics/mkmad_followup_benchmarks_extra.csv) · [MFIOD с общими метриками](metrics/benchmark_followup_mfiod.csv) · [MFIOD на дополнительных эталонах](metrics/benchmark_followup_mfiod_extra.csv) · [репозиторий автора MFIOD](https://github.com/ChenBaiyang/MFIOD).

## Сводка MFIOD

| Вариант | ROC-AUC | AP | k | Precision@k | P(t) |
|---|---:|---:|---:|---:|---:|
| Hepatitis | 1,000000 | 1,000000 | 1 | 100,00 % | 100,00 % |
| German | 0,970816 | 0,479724 | 4 | 75,00 % | 42,86 % |
| Cardiotocography | 0,864360 | 0,118342 | 9 | 0,00 % | 18,18 % |
| Diabetes | 0,989846 | 0,761164 | 3 | 100,00 % | 76,92 % |
| Heart | 0,995417 | 0,956884 | 1 | 100,00 % | 93,75 % |
| Lymphography | 0,988263 | 0,843651 | 1 | 100,00 % | 83,33 % |

В обоих вариантах сортировки P(t) воспроизвёл таблицу 5 на всех шести эталонах. Ускоренная версия MKMAD повторила все 37 конфигураций Cardiotocography с теми же метриками.
