# Обучение моделей кодовых слов (openWakeWord)

Приложению нужны ONNX-модели для фраз «Нейросаня», «Саша», «Санек». В репозиторий они не входят
(`models/` в `.gitignore`): модели обучаются отдельно и кладутся в `models/wake/`.

## Как это устроено

`OpenWakeWordEngine` (`src/voice_assistant/wake/openwakeword_engine.py`):

- грузит `wakeword_models=[...]` через `openwakeword.model.Model(inference_framework="onnx")`;
- подаёт кадры 16 кГц моно по 1280 сэмплов (80 мс), как требует openWakeWord;
- для каждой модели возвращает `score`; срабатывание — `score >= threshold` слова;
- антидребезг `hit_cooldown_s` (1.2 с) гасит серию хитов на одном слове;
- имена моделей в конфиге (`wake.words[].model`) — это имена файлов в `wake.model_dir`.

Служебные модели openWakeWord (melspectrogram, embedding) ищутся внутри пакета `openwakeword`
(`openwakeword/resources/models`); их можно поставить так:

```bash
uv run python -c "import openwakeword.utils as u; u.download_models()"
```

## Вариант A (основной): обучение кастомных моделей openWakeWord

Официальный репозиторий: <https://github.com/dscripka/openWakeWord> (раздел «Custom Models», ноутбук
`openwakeword_train_custom_model.ipynb` / Colab). Порядок в общем виде:

1. **Позитивные данные.** Фраза генерируется синтетически через Piper TTS (`piper-sample-generator`) в
   десятках голосов и с разными скоростями/интонациями, плюс ваши реальные записи фразы. Для «Нейросаня»
   полезно добавить варианты произношения: «нейросаня», «нейро саня», «нейросань», «нейросанечка» и т.п.
2. **Негативные данные.** Фоновая речь, шум, музыка, а для «Саша»/«Санек» — обязательно много речи с этими
   именами (чтобы модель требовала именно обращения, а не любого упоминания). В ноутбуке есть загрузка
   негативов и «hard negatives» из предобученных моделей.
3. **Обучение** (стандартный пайплайн openWakeWord: признаки mel + embedding → небольшая голова → калибровка
   порога). На выходе — ONNX-файл модели.
4. **Проверка.** Прогоните модель на записях: свои фразы (10–20 повторов в разных условиях) и фоновые
   разговоры/видео. Метрики: доля пропусков (FRR) и ложных срабатываний в час (FAR). Подберите `threshold`
   по логам приложения: строка `Кодовое слово: «…» (score …)` пишется на каждый хит.

Положите файлы с именами из конфига:

```
models/wake/neyrosanya.onnx   → phrase = "Нейросаня", threshold = 0.5
models/wake/sasha.onnx        → phrase = "Саша",     threshold = 0.8
models/wake/sanek.onnx        → phrase = "Санек",    threshold = 0.8
```

> Точные шаги обучения зависят от версии openWakeWord — сверяйтесь с README репозитория и ноутбуком.

## Вариант B (запасной): Porcupine (Picovoice)

Если качество openWakeWord для «Нейросаня» не устроит:

1. В Picovoice Console (<https://console.picovoice.ai/>) создайте русское кодовое слово, скачайте `.ppn`
   (бесплатно для личного использования).
2. Реализуйте `PorcupineEngine` — адаптер к `WakeEngine` (`feed`/`apply_thresholds`/`close`) на `pvporcupine`;
   добавьте extra-зависимость. Контроллер и конфиг менять не нужно — интерфейс уже есть (D-002).
   Сейчас этот адаптер **не реализован** (см. [deferred.md](deferred.md)).

## Проверка без обучения (как проверялось на macOS)

```bash
uv run python -c "import openwakeword.utils as u; u.download_models(model_names=['alexa'])"
```

Затем в тестовом конфиге:

```toml
[wake]
engine = "openwakeword"
model_dir = "<путь к openwakeword/resources/models>"

[[wake.words]]
phrase = "Алекса"
model = "alexa_v0.1.onnx"
threshold = 0.5
```

Синтезируйте «Alexa» (macOS: `say -v Samantha -o alexa.wav --data-format=LEI16@16000 "Alexa"`) и прогоните
`voice-assistant run --wav replay.wav` — в логе должно появиться `Кодовое слово: «Алекса» (score …)`.

## Тюнинг порогов в эксплуатации

- Порог выше → меньше ложных срабатываний, больше пропусков. Начните с 0.5 для основного слова и 0.8–0.9
  для вторичных.
- Меняйте `wake.words[].threshold` в `config.toml` на лету — hot-reload применит без перезапуска.
- Смотрите `score` в логах: если реальные срабатывания дают 0.6–0.7, а фон — 0.3–0.4, порог 0.55 разделит их.
- Помните: при срабатывании «Саша»/«Санек» во время `SPEAKING` приложение записывает окно 1 с и проверяет
  стоп-слово через STT — ложное срабатывание кодового слова само по себе ответ не прервёт (FR-6.8).
