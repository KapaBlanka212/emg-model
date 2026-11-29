# EMG · от Colab до ONNX

Код для Ninapro DB2 и DB3. Обучение выполняется в Colab. FastAPI и Prometheus запускаются на машине с Docker. [Ninapro DB2](https://ninapro.hevs.ch/instructions/DB2.html) · [Ninapro DB3](https://ninapro.hevs.ch/instructions/DB3.html)

## Colab

Откройте [00_pipeline.ipynb](00_pipeline.ipynb) в Colab через вкладку GitHub, указав `KapaBlanka212/emg-model`. Первая ячейка подключит Google Drive и клонирует ветку `main` в `/content/emg-model`. Клон используется до отключения среды выполнения. Для работы с другой веткой задайте `COLAB_GIT_BRANCH` перед первым запуском. Для обучения нейросетей выберите GPU.

Скопируйте `.env.example` в `MyDrive/ETRI_EMG/.env`, чтобы задать базу, протокол, участника или пути. Относительные пути считаются от папки `.env`, переменные среды имеют приоритет. Путь к файлу можно задать через `COLAB_ENV_FILE`, а точку монтирования через `COLAB_DRIVE_MOUNT`. С настройками по умолчанию используется DB2, данные и результаты хранятся в `MyDrive/ETRI_EMG`.

| Ноутбук | Что делает | Что сохраняет |
|---|---|---|
| [00_pipeline.ipynb](00_pipeline.ipynb) | Запускает обе базы, сравнивает модели, персонализирует и сжимает нейросети, экспортирует LiteRT и отправляет результаты в MLflow. | Отчёты, модели FP32/INT8, графики обучения в MLflow |
| [01_train.ipynb](01_train.ipynb) | Готовит выборки и обучает TEMGNet4, Patch Transformer, EMGNet и CatBoost. | Индекс окон, статистики нормализации, чекпойнты, кривые валидации |
| [02_compare.ipynb](02_compare.ipynb) | Сравнивает сохранённые модели по одинаковому test. Показывает macro-F1 по участникам, precision, recall, FPR и ошибки покоя. | Таблицы по моделям, участникам и классам, график F1 |
| [03_personalize_tune.ipynb](03_personalize_tune.ipynb) | Сравнивает замороженную модель, дообучение классификатора и дообучение всей сети. Экспортирует выбранную модель в ONNX FP32. | Таблицы метрик и разницы F1, веса, выбранный ONNX и отчёт о совпадении с PyTorch |

Для каждого прогона укажите в `.env` нужную базу (`DATABASE=DB2` или `DATABASE=DB3`) и выполните ноутбуки 01–03. Второй и третий ноутбуки читают последний завершённый прогон с отложенным участником выбранной базы. Для конкретного прогона укажите `RUN_DIR`. Для продолжения прогона с той же конфигурацией укажите его папку в `RESUME_RUN`.

Поддерживаются существующие `MyDrive/ETRI_EMG/DB2/prepared` и `DB3/prepared` с `manifest.json` и NPY. Ноутбуки копируют записи в локальный кеш Colab для быстрого доступа. При отсутствии манифеста первый ноутбук скачивает выбранных участников. Если MAT уже скачаны, поместите их в `MyDrive/ETRI_EMG/raw/DB2` или `raw/DB3` и задайте `DOWNLOAD_IF_MISSING=0`.

### Полный прогон и проверка на устройстве

Пайплайн запускается из Colab или из Linux с Python 3.12 или 3.13. Для короткой проверки можно задать `--databases DB2 --epochs 1 --personal-epochs 1 --compression-epochs 1`. Профиль `requirements-pipeline.txt` и флаг `--skip-edge` позволяют запускать обучение и сжатие без LiteRT.

```bash
python -m pip install -r requirements-edge.txt
python -m emg.pipeline --data-dir /path/to/ETRI_EMG --cache-dir /tmp/ninapro_cache
```

- В MLflow сохраняются параметры обучения, ревизия кода, SHA-256 индекса выборки, кривые валидации, таблицы сравнения и артефакты LiteRT. Укажите `MLFLOW_TRACKING_URI` для общего сервера. Однопользовательский запуск сохраняет `mlflow.db` и `mlflow-artifacts` в каталоге данных. Для просмотра локально запустите `mlflow server --backend-store-uri sqlite:////path/to/ETRI_EMG/mlflow.db`.
- Для TEMGNet4, Patch Transformer и EMGNet оцениваются frozen, head и full. Для выбранного по валидации FP32-варианта строится структурно прореженная модель через Torch-Pruning. Более узкий student той же архитектуры обучается через NVIDIA Model Optimizer сначала на общей выборке, затем на персональных повторах S1. CatBoost участвует в сравнении базовых моделей.
- LiteRT Torch экспортирует каждую нейросеть. LiteRT Quantizer калибруется на `personal_val`. Для FP32 и INT8 в `edge_comparison.csv` сохраняются размер файла, macro-F1 на `personal_test`, число INT8-тензоров и P50/P95 вызова LiteRT на машине запуска. Отчёт `edge_failures.json` показывает ошибки по архитектурам. В INT8-варианте TEMGNet4 операция добавления CLS-токена через `CONCATENATION` остаётся в FP32 из-за ограничения LiteRT Quantizer 0.11.

На целевой машине сравните один и тот же `.tflite` при одинаковом числе потоков. `emg.benchmark_edge` запускает официальный `benchmark_model` и сохраняет его вывод. Выполняйте обычный замер и отдельный прогон с `--profile`, чтобы проверить список делегированных операций. С `--mlflow-run-id` журнал будет добавлен к прогону на сервере из `MLFLOW_TRACKING_URI`. На Android требуется сборка `benchmark_model` для arm64 с поддержкой NNAPI. NNAPI устарел в Android 15. На Linux ARM64 используется Arm NN Delegate с бэкендом `CpuAcc`. [TensorFlow Lite benchmark](https://github.com/tensorflow/tensorflow/blob/master/tensorflow/lite/tools/benchmark/README.md) · [Arm NN Delegate](https://arm-software.github.io/armnn/latest/md_delegate__build_guide_native.html) · [Android NNAPI](https://developer.android.com/ndk/guides/neuralnetworks/migration-guide)

```bash
python -m emg.benchmark_edge --backend xnnpack --benchmark ./benchmark_model --model int8.tflite --output xnnpack.txt
python -m emg.benchmark_edge --backend armnn --benchmark ./benchmark_model --model int8.tflite \
  --delegate /path/to/libarmnnDelegate.so --output armnn.txt
python -m emg.benchmark_edge --backend nnapi --adb adb --benchmark /data/local/tmp/benchmark_model \
  --model /data/local/tmp/int8.tflite --output nnapi.txt
```

Для импорта уже обученных FP32 TEMGNet4 или CNN из предыдущего Colab добавьте `"legacy_run": str(DRIVE / DATABASE / "runs" / "<старый каталог>")` в конфигурацию соответствующей модели. Импорт сверяет индекс окон, нормализацию и параметры запуска, затем строго загружает веса. Для сравнения на новом разбиении обучите модели заново.

### Протоколы

- **Отложенный S1 в DB2 и DB3, по умолчанию.** В `held_out_subject` окна S1 выделяются в `personal_train` (1, 3, 4), `personal_val` (6) и `personal_test` (2, 5). Остальные участники используют эти же группы повторов в общих train, val и test. В `comparison_held_out.csv` сравниваются базовые модели на S1. В `tuning_comparison.csv` сравниваются замороженная модель и два режима дообучения на тех же окнах S1. Для сравнения FP32 используйте строки `argmax` и колонки `macro_f1` и `delta_vs_fp32`.
- **DB2, отложенные повторы.** Задайте `SPLIT_PROTOCOL=known_subject_repetitions` и оставьте `TARGET_SUBJECT` пустым. Персонализация использует повтор 2 выбранного участника, настраивает модель по повтору 6 и измеряет качество на повторе 5. Для глобальной оценки задайте `PERSONAL_SUBJECT=global`.
- **Новый участник.** Задайте `SPLIT_PROTOCOL=unseen_subject` и нужный `TARGET_SUBJECT`. Третий ноутбук использует `personal_train`, `personal_val` и `personal_test` этого участника.

### Дообучение и PEFT

Текущий эксперимент сравнивает в PyTorch замороженную модель, дообучение классификатора и дообучение всей сети. В режиме `head` обучаются только веса и смещение последнего линейного слоя `self.head`. `BaseFinetuning` в PyTorch Lightning применяется при обучении через `Trainer`, когда требуется замораживать и размораживать слои по расписанию. Этот колбэк позволяет добавлять размороженные параметры в оптимизатор. [Документация Lightning](https://lightning.ai/docs/pytorch/stable/optional-api/api/lightning.pytorch.callbacks.BaseFinetuning)

Для параметроэффективного дообучения (**PEFT**) можно добавить отдельный режим **LoRA**. Hugging Face PEFT позволяет подключать адаптеры к собственным моделям `torch.nn.Module`. В `LoraConfig(target_modules=...)` указываются имена поддерживаемых слоёв модели, а `modules_to_save=["head"]` позволяет дообучать и сохранять классификатор вместе с адаптерами. Для TEMGNet4 кандидаты на LoRA — `encoder.linear1` и `encoder.linear2`. [Руководство PEFT по собственным моделям](https://huggingface.co/docs/peft/developer_guides/custom_models)

Для оценки LoRA следует использовать то же разбиение S1 и сравнить macro-F1 на повторах 2 и 5, число и долю обучаемых параметров. Для экспорта отдельно требуется проверить, что после слияния адаптеров модель сохраняет предсказания.

Нормализация считается по уникальным отсчётам train. Порог покоя подбирается на val. Для целочисленных артефактов полный пайплайн использует LiteRT Quantizer.

## Результаты Ninapro DB2

В обоих экспериментах использованы 8 каналов и 18 классов, включая покой. Повторы 1, 3 и 4 использованы для обучения, 6 — для валидации, 2 и 5 — для теста. В таблицах приведён macro-F1 по 18 классам. Для групп участников сначала вычисляется macro-F1 каждого участника, затем берётся среднее.

### Отложенный участник S1

Прогон `DB2_held_out_subject_20261129T192029491996Z`. Базовые модели обучались на S2–S40. Общий тест содержит 221 283 окна этих 39 участников, тест S1 — 5 679 окон, из них 3 341 окно покоя (58,8%).

| Базовая модель | S2–S40 `argmax` | S2–S40 `rest_limit` | S1 `argmax` | S1 `rest_limit` |
|---|---:|---:|---:|---:|
| TEMGNet4 | 0,4933 | 0,4949 | **0,2958** | **0,3227** |
| Patch Transformer | **0,5610** | **0,5997** | 0,2479 | 0,2838 |
| EMGNet | 0,4668 | 0,4732 | 0,2801 | 0,3200 |
| CatBoost | 0,4746 | 0,4684 | 0,2957 | 0,3163 |

Patch Transformer лидировал на S2–S40 и занял последнее место на S1 при обоих правилах решения. На S1 базовые TEMGNet4 и CatBoost различались всего на 0,00016 macro-F1 при `argmax`. Источники — `comparison.csv` и `comparison_held_out.csv`.

<img src="docs/results/db2-comparison.png" width="410" alt="DB2. Macro-F1 четырёх базовых моделей на тесте S2–S40 при argmax и rest_limit">
<img src="docs/results/db2-comparison-held-out.png" width="410" alt="DB2. Macro-F1 четырёх базовых моделей на отложенном S1 при argmax и rest_limit">

<details>
<summary>Кривые обучения DB2</summary>

![DB2. Валидационный macro-F1 нейросетей по эпохам](docs/results/db2-learning-curves.png)

</details>

#### Персонализация TEMGNet4

Дообучение шло до 6 эпох с `lr=0.0001`. По `personal_val` выбран вариант `encoder_and_head` с macro-F1 0,5567. Все варианты оценены на одних и тех же окнах `personal_test` S1.

| Вариант | Macro-F1 `argmax` | Macro-F1 `rest_limit` | Покой → движение `rest_limit` | Движение → покой `rest_limit` |
|---|---:|---:|---:|---:|
| Замороженная модель | 0,2958 | 0,3227 | 3,98% | 15,48% |
| Дообучение классификатора | 0,3437 | 0,3599 | 3,92% | 15,27% |
| Дообучение всей сети | **0,5984** | **0,6002** | 5,18% | 9,88% |

![DB2. Macro-F1 на S1 для трёх режимов персонализации TEMGNet4](docs/results/db2-personalization.png)

- При `argmax` дообучение классификатора дало +0,0479 macro-F1 к замороженной модели, дообучение всей сети — +0,3026.
- Для дообученной сети `rest_limit` снизил долю ложных активаций в покое с 6,91% до 5,18%. Доля движений, распознанных как покой, выросла с 7,96% до 9,88%. Целевой уровень ложных активаций на валидации составлял 5%.
- При `rest_limit` F1 вырос во всех 18 классах относительно замороженной модели. Самые низкие значения после дообучения — у классов 10 (0,183) и 11 (0,247).

Сохранён `encoder_and_head_rest_limit.onnx` (FP32, 245,9 КиБ). Согласно отчёту экспорта, на 18 окнах валидации максимальное абсолютное расхождение логитов PyTorch и ONNX Runtime составило `6,2 × 10⁻⁶`. Отдельный запуск ONNX Runtime на CPU подтвердил загрузку модели и получение 18 конечных логитов на нулевом окне формы `[1, 400, 8]`. Источники — `selection.json`, `tuning_comparison.csv`, `tuning_by_class.csv` и `encoder_and_head_rest_limit.parity.json`.

### Отложенные повторы у известных участников

В отдельном эксперименте `known_subject_repetitions` все 40 участников присутствовали в обучении и валидации. На повторе 6 получены следующие значения macro-F1 по `validation_ablation.csv` и `validation_by_subject.csv`.

| Модель (`sqrt_ce`) | Среднее по 40 участникам | Медиана |
|---|---:|---:|
| TEMGNet4 | **0,4703** | **0,4665** |
| CatBoost | 0,4497 | 0,4537 |
| EMGNet | 0,4215 | 0,4216 |

TEMGNet4 опередил CatBoost в среднем на 0,0206 macro-F1 и набрал наибольший F1 среди трёх моделей у 23 из 40 участников. В этом архиве доступны только валидационные метрики. Оценка переноса на нового участника ограничена S1. Метрики INT8 и задержки инференса в этих прогонах отсутствуют.

## Результаты Ninapro DB3

### Отложенный участник S1

Прогон `DB3_held_out_subject_20261129T223103959491Z` использует 8 каналов, 18 классов и тот же протокол повторов, что DB2. Базовые модели обучались на S2–S11. Общий тест содержит 56 449 окон этих 10 участников, тест S1 — 5 753 окна, из них 2 225 окон покоя (38,7%). Значения в таблице — macro-F1 с усреднением по участникам.

| Базовая модель | S2–S11 `argmax` | S2–S11 `rest_limit` | S1 `argmax` | S1 `rest_limit` |
|---|---:|---:|---:|---:|
| TEMGNet4 | 0,3023 | 0,2758 | **0,1225** | **0,1215** |
| Patch Transformer | 0,3440 | **0,3083** | 0,1139 | 0,1207 |
| EMGNet | 0,3346 | 0,3025 | 0,0858 | 0,0850 |
| CatBoost | **0,3469** | 0,3043 | 0,1084 | 0,1063 |

На S2–S11 лидировал CatBoost при `argmax` и Patch Transformer при `rest_limit`. На общем тесте `rest_limit` снизил macro-F1 всех четырёх моделей относительно `argmax`. На S1 TEMGNet4 лидировал при обоих правилах. Источники — `comparison.csv` и `comparison_held_out.csv`.

<img src="docs/results/db3-comparison.png" width="410" alt="DB3. Macro-F1 четырёх базовых моделей на тесте S2–S11 при argmax и rest_limit">
<img src="docs/results/db3-comparison-held-out.png" width="410" alt="DB3. Macro-F1 четырёх базовых моделей на отложенном S1 при argmax и rest_limit">

<details>
<summary>Кривые обучения DB3</summary>

![DB3. Валидационный macro-F1 нейросетей по эпохам](docs/results/db3-learning-curves.png)

</details>

#### Персонализация TEMGNet4

Дообучение выполнено за 6 эпох с `lr=0.0001`. По `personal_val` выбран вариант `encoder_and_head` с macro-F1 0,2902. Все варианты оценены на одних и тех же окнах `personal_test` S1.

| Вариант | Macro-F1 `argmax` | Macro-F1 `rest_limit` | Покой → движение `rest_limit` | Движение → покой `rest_limit` |
|---|---:|---:|---:|---:|
| Замороженная модель | 0,1225 | 0,1215 | 8,36% | 51,98% |
| Дообучение классификатора | 0,1302 | 0,1317 | 8,36% | 50,99% |
| Дообучение всей сети | **0,3055** | **0,3083** | 12,63% | 45,21% |

![DB3. Macro-F1 на S1 для трёх режимов персонализации TEMGNet4](docs/results/db3-personalization.png)

- При `argmax` дообучение классификатора дало +0,0078 macro-F1 к замороженной модели, дообучение всей сети — +0,1830.
- У дообученной сети `rest_limit` снизил долю движений, распознанных как покой, с 48,27% до 45,21%. Доля ложных активаций в покое выросла с 10,34% до 12,63% при целевых 5% на валидации.
- При `rest_limit` полное дообучение повысило F1 в 17 из 18 классов. Для класса 7 F1 снизился с 0,325 до 0,193.

Сохранён `encoder_and_head_rest_limit.onnx` (FP32, 245,9 КиБ). Согласно `encoder_and_head_rest_limit.parity.json`, максимальное абсолютное расхождение логитов PyTorch и ONNX Runtime на 18 окнах валидации составило `5,96 × 10⁻⁶`. Отдельный запуск ONNX Runtime на CPU подтвердил получение 18 конечных логитов на нулевом окне формы `[1, 400, 8]`.

Источники метрик персонализации — `selection.json`, `tuning_comparison.csv` и `tuning_by_class.csv`. Остальные каталоги DB3 содержат разбиения и отдельные артефакты обучения. В предоставленных архивах отсутствуют метрики `known_subject_repetitions`, результаты INT8 и замеры задержки. Оценка переноса на нового участника ограничена S1.

## FastAPI и мониторинг

Скачайте выбранный `.onnx` из третьего ноутбука. Из корня репозитория укажите путь к файлу и поднимите сервисы.

```powershell
$env:MODEL_FILE = (Resolve-Path .\artifacts\model.onnx).Path
docker compose up --build -d
docker compose ps
```

- [Swagger UI](http://localhost:8000/docs) показывает контракт.
- `GET /health` подтверждает загрузку графа и успешный пробный инференс.
- `GET /v1/model` возвращает идентификатор и контрольную сумму модели, размеры окна, порядок каналов и классов, фильтр и правило решения.
- `POST /v1/predict` принимает `{"samples": [[...], ...]}` формы `[отсчёт, канал]`. На вход подаются окна после причинной фильтрации, как в подготовленных NPY. Нормализация уже включена в граф.
- `GET /metrics` отдаёт счётчики запросов и классов, задержку API и ONNX, уверенность и версию модели. [Prometheus](http://localhost:9090) хранит метрики и сигнализирует о недоступности сервиса, ответах 5xx и P95 инференса выше 50 мс. Отправка уведомлений требует подключения Alertmanager.

Например, запрос с нулевым окном проверяет транспорт и контракт. Для проверки предсказаний используйте реальное окно после фильтрации.

```powershell
$base = "http://localhost:8000"
$model = Invoke-RestMethod "$base/v1/model"
$samples = @(1..$model.window | ForEach-Object { ,(@(0.0) * [int]$model.channels) })
$body = @{samples = $samples} | ConvertTo-Json -Depth 4 -Compress
Invoke-RestMethod "$base/v1/predict" -Method Post -ContentType "application/json" -Body $body
```

Офлайн macro-F1 сохраняется в CSV на размеченных окнах. В эксплуатации графики уверенности и частот классов помогают обнаружить изменение распределения. Для измерения эксплуатационного F1 нужны размеченные предсказания.

## Проверка разработки

```text
python -m pip install -r requirements.txt -r api/requirements.txt httpx
python -m unittest discover -s tests -v
docker compose config --quiet
```

Сквозная проверка создаёт маленькие MAT, обучает модели, восстанавливает прогон с диска, проверяет персонализацию, экспортирует ONNX и вызывает HTTP-маршруты без Docker. Для закреплённых версий API используйте Python 3.11, как в Dockerfile.
