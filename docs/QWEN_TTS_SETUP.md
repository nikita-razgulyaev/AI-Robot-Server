# Qwen3-TTS VoiceDesign — установка и настройка

## Что добавлено

- Новый режим TTS: `qwen` (рядом с `local` / Silero и `cloud` / edge-tts)
- Класс `QwenTTSEngine` в `modules/tts.py`
- Секция `tts.qwen` в `config.yaml`
- Кнопка **Qwen** в веб-панели
- Поддержка `mode=qwen` в `POST /ai_mode`

Голос задаётся **текстовым описанием** (`instruct`), без reference-аудио.

## 1. Где скачать модель

Официальный репозиторий Hugging Face:

```
https://huggingface.co/Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign
```

Размер весов ~3.5–4.5 ГБ (bf16). Лицензия Apache 2.0.

Альтернативы:
- ModelScope (удобно из РФ/Китая): `https://modelscope.cn/models/Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign`
- GGUF-конверсии (community): ищите `qwen3-tts-1.7b-voicedesign-GGUF` на HF

## 2. Установка зависимостей

```bash
# в активированном venv проекта
pip install -U qwen-tts

# рекомендуется (для GPU и ускорения)
pip install -U torch torchaudio --index-url https://download.pytorch.org/whl/cu121   # под свою CUDA
# опционально для flash-attn (ускоряет attention на GPU):
# pip install flash-attn --no-build-isolation
```

`qwen-tts` сам подтянет нужные transformers / accelerate.

## 3. Конфигурация

В `config.yaml`:

```yaml
tts:
  mode: "qwen"          # local | cloud | qwen
  qwen:
    model: "Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign"
    device: "auto"      # auto | cuda:0 | cpu
    dtype: "bfloat16"   # bfloat16 | float16 | float32
    attn_implementation: "flash_attention_2"  # или sdpa / none
    language: "Russian"
    instruct: >-
      Спокойный, чуть хрипловатый мужской голос средней высоты,
      мудрый страж Великого Древа, с лёгкой торжественностью и теплотой.
      Речь размеренная, уверенная, без спешки.
```

При первом запуске с `mode: qwen` модель скачается автоматически в кэш Hugging Face (`~/.cache/huggingface/`).

Чтобы скачать заранее:

```bash
huggingface-cli download Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign
# или
python -c "from qwen_tts import Qwen3TTSModel; Qwen3TTSModel.from_pretrained('Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign')"
```

## 4. Запуск

```bash
# обычный старт сервера
python websocket_server.py
```

В панели управления появится кнопка **Qwen**.  
Переключение режимов также через API:

```bash
curl -X POST http://localhost:8765/ai_mode -F module=tts -F mode=qwen
```

Смена описания голоса (instruct) на лету — через тот же endpoint, что и speaker:

```bash
curl -X POST http://localhost:8765/tts_speaker   -F 'speaker=Глубокий бархатный мужской голос, спокойный, с лёгкой хрипотцой'
```

В режиме `qwen` параметр `speaker` трактуется как новый `instruct`.

## 5. Рекомендации по железу

| Устройство      | dtype     | Ожидаемое поведение                          |
|-----------------|-----------|----------------------------------------------|
| NVIDIA GPU ≥ 8 ГБ | bfloat16 / float16 | комфортно, низкая задержка                  |
| NVIDIA 6–8 ГБ   | float16 / 8-bit community quant | ок                                         |
| Только CPU      | float32 / float16 | медленно (секунды на фразу), но работает   |

Для слабого ноутбука лучше оставить `cloud` (edge-tts) или `local` (Silero) и включать `qwen` только когда есть GPU.

## 6. Пересборка кэша быстрых ответов

После выбора финального instruct:

```bash
python scripts/build_audio_cache.py
```

(скрипт использует текущий TTS-движок из конфига)

## 7. Fine-tuning (опционально)

Базовый VoiceDesign уже хорошо следует instruct.  
Если нужна ещё большая стабильность «фирменного» голоса Сорена:

1. Сгенерируй 20–50 коротких фраз текущим instruct.
2. Или возьми чистые записи + транскрипты.
3. Используй community LoRA-скрипты / официальный finetuning для Base-моделей Qwen3-TTS (см. `QwenLM/Qwen3-TTS/finetuning`).

После обучения укажи путь к адаптеру/мерженной модели в `tts.qwen.model`.

## Быстрая проверка

```python
from qwen_tts import Qwen3TTSModel
import torch, soundfile as sf

model = Qwen3TTSModel.from_pretrained(
    "Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign",
    device_map="cuda:0",
    dtype=torch.bfloat16,
)
wavs, sr = model.generate_voice_design(
    text="Привет. Я Сорен, страж Великого Древа.",
    language="Russian",
    instruct="Спокойный, чуть хрипловатый мужской голос, мудрый страж.",
)
sf.write("soren_test.wav", wavs[0], sr)
print("OK", sr)
```
