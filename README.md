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
| [03_personalize_tune.ipynb](03_personalize_tune.ipynb) | Сравнивает замороженную модель, дообучение головы и дообучение всей сети. Экспортирует выбранную модель в ONNX FP32. | Таблицы метрик и разницы F1, веса, выбранный ONNX и отчёт о совпадении с PyTorch |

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

Текущий эксперимент сравнивает в PyTorch замороженную модель, дообучение классификационной головы и дообучение всей сети. `BaseFinetuning` в PyTorch Lightning применяется при обучении через `Trainer`, когда требуется замораживать и размораживать слои по расписанию. Этот колбэк позволяет добавлять размороженные параметры в оптимизатор. [Документация Lightning](https://lightning.ai/docs/pytorch/stable/optional-api/api/lightning.pytorch.callbacks.BaseFinetuning)

Для параметроэффективного дообучения (**PEFT**) можно добавить отдельный режим **LoRA**. Hugging Face PEFT позволяет подключать адаптеры к собственным моделям `torch.nn.Module`. В `LoraConfig(target_modules=...)` указываются имена поддерживаемых слоёв модели, а `modules_to_save=["head"]` позволяет дообучать и сохранять классификационную голову вместе с адаптерами. Для TEMGNet4 кандидаты на LoRA — `encoder.linear1` и `encoder.linear2`. [Руководство PEFT по собственным моделям](https://huggingface.co/docs/peft/developer_guides/custom_models)

Для оценки LoRA следует использовать то же разбиение S1 и сравнить macro-F1 на повторах 2 и 5, число и долю обучаемых параметров. Для экспорта отдельно требуется проверить, что после слияния адаптеров модель сохраняет предсказания.

Нормализация считается по уникальным отсчётам train. Порог покоя подбирается на val. Для целочисленных артефактов полный пайплайн использует LiteRT Quantizer.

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
