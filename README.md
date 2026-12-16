# Telecom Infrastructure Defect Detection

## Данные и обучение

1. После аудита в манифесте было 622 изображения из CVAT. Из 11 исходных классов получили 7 целевых. Визуально близкие снимки сгруппировали перед разбиением. После исключения неподходящих кадров и дубликатов осталось 490 изображений для разработки и 87 для теста.
2. В последнем завершённом прогоне выбрали E06 по macro Recall на первом validation-фолде. Это YOLO11s с входом 640 и стандартными аугментациями. Гиперпараметры подобрали через Optuna. Средний macro Recall на трёх validation-фолдах при confidence 0.25 составил 0.303, стандартное отклонение составило 0.047.
3. Финальную модель E14 обучили 45 эпох на всех 490 изображениях development-выборки. Поклассовые пороги confidence подобрали по предсказаниям на validation-фолдах. Чекпойнт занимает 19.2 МБ.

## Результаты финальной модели

| Метрика на 87 тестовых изображениях | Значение |
| --- | ---: |
| Macro Precision | 0.157 |
| Macro Recall | 0.352 |
| Macro F1 | 0.204 |
| mAP50 | 0.298 |
| mAP50-95 | 0.124 |

Оценка выполнена с NMS IoU 0.40, выбранным на validation. Precision, Recall и F1 рассчитаны с поклассовыми порогами, mAP считается по ранжированным предсказаниям. Групповой bootstrap-интервал для macro Recall на уровне 95% составляет 0.293-0.519. В тесте нет подтверждённых отрицательных кадров, поэтому частота ложных срабатываний на исправном оборудовании отдельно не оценивалась.

Таблица взята из последней сохранённой оценки в `artifacts/metrics/holdout/`. Сохранённые выводы в исходном ноутбуке могут относиться к более раннему прогону.

## Запуск

Пайплайн запускается из корня репозитория в Python 3.12. После клонирования распакуйте архив defects.zip в `defects/`. Для этого понадобится установленный Git LFS.

```sh
git lfs pull --include="defects.zip"
unzip defects.zip -d defects
```

```sh
uv sync --locked
uv run jupyter nbconvert --to notebook --execute pipeline.ipynb --output pipeline.executed.ipynb --ExecutePreprocessor.timeout=-1
```

По умолчанию используется экспорт `defects/`. В `configs/pipeline.yaml` можно указать другой YOLO-экспорт, список подтверждённых отрицательных примеров и демонстрационное изображение. Для SAM разместите реальные фоновые изображения в `data/backgrounds/`, сохраняя информацию об источнике и лицензии. Для разделения на train, validation и test нужны как минимум три разных фона. Первое обращение к YOLO или SAM может скачать предобученные веса в `models/`.

Ноутбук запускает всю матрицу экспериментов при наличии входных данных. Сейчас в ней семь конфигураций, включая YOLO11s с тайлами (E15). E15 проверяли отдельно на первом validation-фолде. Лимиты эпох и число попыток Optuna задаются в `configs/experiments.yaml`.

Раздел Robustness testing оценивает только финальную модель. Демо показывает три воспроизводимо выбранных снимка из теста и до восьми боксов на снимок. Для каждого класса применяется максимум из поклассового порога и `demo_confidence_floor` (0.35).

Отчёты, разбиения и артефакты находятся в `artifacts/`. Веса и производные данные хранятся локально. Группировка по визуальному сходству и временным меткам эвристическая. Проверяйте пары в `artifacts/manifests/pairs.csv` при добавлении новых серий.

## Фоны локального прогона

Фотографии использованы как исходники композитинга. Размер и кадрирование подгоняются автоматически.

| Локальный файл | Автор или коллекция | Страница источника |
| --- | --- | --- |
| sky.jpg | Perumalnadar | [Clear Blue Sky](https://commons.wikimedia.org/wiki/File:Clear_Blue_Sky.jpg) |
| vegetation.jpg | Agness Abubakar Saidi | [Forest canopy view from the base of a tree](https://commons.wikimedia.org/wiki/File:Forest_canopy_view_from_the_base_of_a_tree.jpg) |
| forest.jpg | SpessiG | [Landscape of a wild forest](https://commons.wikimedia.org/wiki/File:Landscape_of_a_wild_forest.jpg) |
| urban.jpg | Lesekreis | [NYC Manhattan Skyline 1](https://commons.wikimedia.org/wiki/File:NYC_Manhattan_Skyline_1.JPG) |
| walls.jpg | Bango Textures | [Brick Wall Building](https://commons.wikimedia.org/wiki/File:Brick_Wall_Building.jpg) |
| industrial.jpg | Коллекция на Wikimedia Commons | [Exterior of a Factory](https://commons.wikimedia.org/wiki/File:Exterior_of_a_Factory(GN05169).jpg) |

Сведения об авторстве и лицензии приведены на страницах исходных файлов.

## Память

Обучение выполняется последовательно с `workers: 0`. Перед новым обучением и первым обращением к SAM проверяется доступная память. Пороги и время ожидания задаются в `execution` в `configs/pipeline.yaml`. При ограниченной свободной VRAM размер пакета автоматически уменьшается. Блокировка в каталоге кеша исключает запуск двух экземпляров в одном workspace.
