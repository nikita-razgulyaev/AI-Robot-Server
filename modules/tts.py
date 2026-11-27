"""TTS модуль — синтез речи
Поддерживаемые движки:
  - local       : Silero (PyTorch)
  - cloud       : edge-tts (Microsoft, бесплатно)
  - qwen        : Qwen3-TTS VoiceDesign (голос по текстовому описанию)
  - qwen_clone  : Qwen3-TTS Base (клонирование по reference-аудио, обрезка до max_ref_sec)
"""
import io
import wave
import logging
import asyncio
import time
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from config.settings import (
    TTS_MODE, SAMPLE_RATE, BASE_DIR,
    FREETTS_VOICE, FREETTS_SPEED, SILERO_SPEAKER,
    QWEN_TTS_MODEL, QWEN_TTS_DEVICE, QWEN_TTS_DTYPE,
    QWEN_TTS_INSTRUCT, QWEN_TTS_LANGUAGE, QWEN_TTS_ATTN,
    QWEN_CLONE_MODEL, QWEN_CLONE_REF_AUDIO, QWEN_CLONE_REF_TEXT,
    QWEN_CLONE_MAX_REF_SEC, QWEN_CLONE_XVECTOR_ONLY,
)

logger = logging.getLogger(__name__)

_tts_async_executor = ThreadPoolExecutor(max_workers=2, thread_name_prefix="tts-async")


def _run_async(coro):
    """Синхронно выполняет coroutine, безопасно независимо от того, есть ли
    уже активный event loop в текущем потоке."""
    future = _tts_async_executor.submit(asyncio.run, coro)
    return future.result()


class FreeTTSEngine:
    """Бесплатный облачный синтез речи через edge-tts (Microsoft Edge TTS).
    Вызывает edge_tts напрямую из Python (без subprocess/CLI и без временных
    файлов на диске) — это убирает ~0.5-1 сек накладных расходов на каждый
    запуск отдельного процесса, что особенно заметно на слабом CPU."""

    def __init__(self):
        self.voice = FREETTS_VOICE
        self.speed = FREETTS_SPEED
        self._check_edge_tts()
        logger.info(f"☁️ FreeTTS (edge-tts) инициализирован: voice={self.voice}, speed={self.speed}")

    def _check_edge_tts(self):
        """Проверяет, установлен ли пакет edge-tts"""
        try:
            import edge_tts  # noqa: F401
        except ImportError:
            logger.warning("Пакет edge-tts не найден. Установи: pip install edge-tts")

    def synthesize(self, text: str, speaker: str = None) -> bytes:
        """Синтезирует речь через edge_tts (Python API), возвращает PCM 16-bit 48kHz"""
        try:
            import edge_tts
            import soundfile as sf
            import librosa
            import numpy as np

            voice = self.voice
            speed_pct = int((self.speed - 1.0) * 100)
            rate_arg = f"+{speed_pct}%" if speed_pct >= 0 else f"{speed_pct}%"

            async def _stream_mp3() -> bytes:
                communicate = edge_tts.Communicate(text, voice, rate=rate_arg)
                buf = bytearray()
                async for chunk in communicate.stream():
                    if chunk["type"] == "audio":
                        buf.extend(chunk["data"])
                return bytes(buf)

            mp3_bytes = _run_async(_stream_mp3())
            if not mp3_bytes:
                logger.error("edge-tts вернул пустой ответ")
                return b""

            audio, sr = sf.read(io.BytesIO(mp3_bytes))

            if sr != 48000:
                audio = librosa.resample(audio, orig_sr=sr, target_sr=48000)

            if len(audio.shape) > 1:
                audio = audio.mean(axis=1)

            if audio.size > 0:
                max_val = max(abs(audio).max(), 1e-9)
                audio = audio / max_val * 32767
            audio_int16 = audio.astype("int16")
            return audio_int16.tobytes()

        except ImportError as e:
            logger.error(f"Библиотека не установлена: {e}. Установи: pip install edge-tts soundfile librosa numpy")
            return b""
        except Exception as e:
            status = getattr(e, "status", None)
            if status == 403:
                logger.error("Ошибка FreeTTS (edge-tts): Microsoft отклонил запрос (HTTP 403). "
                             "Обычно лечится обновлением пакета: pip install -U edge-tts")
            elif status:
                logger.error(f"Ошибка FreeTTS (edge-tts): HTTP {status}")
            else:
                logger.error(f"Ошибка FreeTTS (edge-tts): {type(e).__name__}: {str(e)[:200]}")
            return b""

    def synthesize_to_wav(self, text: str, output_path: Path, speaker: str = None) -> Path:
        """Синтезирует в WAV файл (путь обязателен: папка кэша по умолчанию больше не создаётся)"""

        pcm_data = self.synthesize(text)
        if not pcm_data:
            return None

        with wave.open(str(output_path), "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(48000)
            wf.writeframes(pcm_data)

        return output_path

    def get_available_speakers(self) -> list:
        """Возвращает список доступных русских голосов edge-tts"""
        return [
            "ru-RU-SvetlanaNeural",
            "ru-RU-DmitryNeural",
            "ru-RU-EkaterinaNeural",
        ]


class LocalTTSEngine:
    """Локальный синтез речи через Silero (PyTorch)"""

    def __init__(self):
        self.device = None
        self.model = None
        self.sample_rate = 48000
        self.default_speaker = SILERO_SPEAKER
        self._load_model()

    def _load_model(self):
        """Загружает Silero TTS модель"""
        try:
            import torch
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            logger.info(f"Silero TTS device: {self.device}")

            model_url = "https://models.silero.ai/models/tts/ru/v4_ru.pt"
            model_path = Path("./models/silero_v4_ru.pt")
            model_path.parent.mkdir(parents=True, exist_ok=True)

            if not model_path.exists():
                logger.info("Скачивание Silero TTS модели...")
                torch.hub.download_url_to_file(model_url, model_path)
                logger.info("Silero модель скачана")

            self.model = torch.package.PackageImporter(model_path).load_pickle(
                "tts_models", "model"
            )
            self.model.to(self.device)

            if hasattr(self.model, "sample_rate"):
                self.sample_rate = self.model.sample_rate

            logger.info(f"Silero TTS загружен, sample_rate={self.sample_rate}")

        except Exception as e:
            logger.error(f"Ошибка загрузки Silero: {e}")
            self.model = None

    def synthesize(self, text: str, speaker: str = None) -> bytes:
        try:
            if self.model is None:
                logger.error("Silero модель не загружена")
                return b""

            speaker = speaker or self.default_speaker

            import torch
            audio = self.model.apply_tts(
                text=text,
                speaker=speaker,
                sample_rate=self.sample_rate
            )

            audio = audio.unsqueeze(0)
            audio_np = audio.squeeze().cpu().numpy()
            audio_np = audio_np / max(abs(audio_np)) * 32767
            audio_int16 = audio_np.astype("int16")
            return audio_int16.tobytes()

        except Exception as e:
            logger.error(f"Ошибка TTS: {e}")
            return b""

    def synthesize_to_wav(self, text: str, output_path: Path, speaker: str = None) -> Path:

        pcm_data = self.synthesize(text, speaker or self.default_speaker)
        if not pcm_data:
            return None

        with wave.open(str(output_path), "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(self.sample_rate)
            wf.writeframes(pcm_data)

        return output_path

    def get_available_speakers(self) -> list:
        return ["xenia", "baya", "kseniya", "aidar"]


class QwenTTSEngine:
    """Локальный синтез через Qwen3-TTS-12Hz-1.7B-VoiceDesign.

    Голос задаётся текстовым описанием (instruct), без reference-аудио.
    Поддерживает русский и ещё 9 языков.
    """

    TARGET_SR = 48000  # единый sample rate для робота / панели

    def __init__(self, lazy: bool = True):
        self.model = None
        self.sample_rate = self.TARGET_SR
        self.instruct = QWEN_TTS_INSTRUCT
        self.language = QWEN_TTS_LANGUAGE
        self.model_id = QWEN_TTS_MODEL
        self.device = QWEN_TTS_DEVICE
        self.dtype_name = QWEN_TTS_DTYPE
        self.attn = QWEN_TTS_ATTN
        self._load_failed = False
        # Ленивая загрузка: не тянем 1.7B в RAM при старте сервера
        # (Whisper + Qwen float32 на CPU часто убивают процесс по OOM).
        if not lazy:
            self._load_model()

    def _load_model(self):
        try:
            import torch
            from qwen_tts import Qwen3TTSModel

            if self.device == "auto":
                device_map = "cuda:0" if torch.cuda.is_available() else "cpu"
            else:
                device_map = self.device

            dtype_map = {
                "bfloat16": torch.bfloat16,
                "float16": torch.float16,
                "float32": torch.float32,
            }
            dtype = dtype_map.get(self.dtype_name.lower(), torch.bfloat16)

            kwargs = {
                "device_map": device_map,
                "dtype": dtype,
            }
            # flash_attention_2 — только если реально установлен flash-attn, иначе sdpa
            attn = self.attn
            if attn and attn != "none" and "cuda" in str(device_map):
                if attn == "flash_attention_2":
                    try:
                        import flash_attn  # noqa: F401
                    except ImportError:
                        logger.warning(
                            "flash-attn не установлен — использую sdpa вместо flash_attention_2"
                        )
                        attn = "sdpa"
                kwargs["attn_implementation"] = attn

            logger.info(
                f"🦉 Загрузка QwenTTS VoiceDesign: {self.model_id} "
                f"({device_map}, {self.dtype_name}, attn={kwargs.get('attn_implementation', 'default')})"
            )
            self.model = Qwen3TTSModel.from_pretrained(self.model_id, **kwargs)
            logger.info(f"🦉 QwenTTS VoiceDesign готов. instruct={self.instruct[:60]}...")

        except ImportError as e:
            logger.error(
                "Пакет qwen-tts не установлен. Выполни:\n"
                "  pip install -U qwen-tts\n"
                f"Ошибка: {e}"
            )
            self.model = None
            self._load_failed = True
        except MemoryError as e:
            logger.error(
                "QwenTTS: не хватило RAM при загрузке (MemoryError). "
                "На CPU float32 для 1.7B нужно ~8+ ГБ свободно. "
                "Переключи TTS на cloud/local или закрой другие программы."
            )
            self.model = None
            self._load_failed = True
        except Exception as e:
            logger.error(f"Ошибка загрузки QwenTTS: {type(e).__name__}: {e}")
            import traceback
            logger.error(traceback.format_exc())
            self.model = None
            self._load_failed = True

    def set_instruct(self, instruct: str):
        """Меняет текстовое описание голоса на лету."""
        self.instruct = instruct or QWEN_TTS_INSTRUCT
        logger.info(f"🦉 QwenTTS instruct → {self.instruct[:80]}...")

    def synthesize(self, text: str, speaker: str = None) -> bytes:
        """
        Синтезирует речь.
        Параметр speaker игнорируется (голос задаётся через instruct).
        Возвращает PCM 16-bit mono 48 kHz.
        """
        if self._load_failed:
            logger.error("QwenTTS ранее не смог загрузиться — пропускаю синтез")
            return b""

        if self.model is None:
            logger.info("🦉 Ленивая загрузка QwenTTS (первый запрос)...")
            self._load_model()
            if self.model is None:
                logger.error("QwenTTS модель не загружена")
                return b""

        if not text or not text.strip():
            return b""

        try:
            import numpy as np
            import librosa
            import traceback

            text_clean = text.strip()
            # Лимит токенов: без него модель иногда не выдаёт EOS и «висит»
            # на сообщении Setting pad_token_id... пока не упрётся в дефолтный потолок.
            # ~30–40 codec-токенов на секунду речи; 80 символов ≈ 4–6 сек → 512 с запасом.
            max_new = min(2048, max(256, 64 + len(text_clean) * 6))

            logger.info(
                f"🦉 QwenTTS generate: chars={len(text_clean)}, max_new_tokens={max_new}, "
                f"lang={self.language}"
            )

            wavs, sr = self.model.generate_voice_design(
                text=text_clean,
                language=self.language,
                instruct=self.instruct,
                max_new_tokens=max_new,
                do_sample=True,
                temperature=0.9,
                top_k=50,
                top_p=1.0,
                repetition_penalty=1.05,
            )

            if not wavs or wavs[0] is None:
                logger.error("QwenTTS вернул пустой список wavs")
                return b""

            audio = wavs[0]

            # Приводим к float32 mono
            if hasattr(audio, "numpy"):
                audio = audio.numpy()
            audio = np.asarray(audio, dtype=np.float32).reshape(-1)
            if audio.size == 0:
                logger.error("QwenTTS: пустой массив сэмплов")
                return b""

            peak = float(np.max(np.abs(audio)))
            if peak < 1e-5:
                logger.error(f"QwenTTS: почти тишина (peak={peak:.2e})")
                return b""

            # Ресемпл до 48 kHz (модель обычно отдаёт 24 kHz)
            if int(sr) != self.TARGET_SR:
                audio = librosa.resample(audio, orig_sr=int(sr), target_sr=self.TARGET_SR)

            audio = audio / peak * 32767.0
            audio_int16 = audio.astype(np.int16)
            logger.info(
                f"🦉 QwenTTS OK: {len(audio_int16)/self.TARGET_SR:.2f}s @ {self.TARGET_SR} Hz"
            )
            return audio_int16.tobytes()

        except Exception as e:
            logger.error(f"Ошибка QwenTTS synthesize: {type(e).__name__}: {e}")
            logger.error(traceback.format_exc())
            return b""

    def synthesize_to_wav(self, text: str, output_path: Path, speaker: str = None) -> Path:
        pcm_data = self.synthesize(text, speaker)
        if not pcm_data:
            return None

        with wave.open(str(output_path), "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(self.TARGET_SR)
            wf.writeframes(pcm_data)
        return output_path

    def get_available_speakers(self) -> list:
        """VoiceDesign не использует фиксированных спикеров — голос задаётся instructом."""
        return ["voice_design (instruct)"]



class QwenCloneTTSEngine:
    """Клонирование голоса через Qwen3-TTS-12Hz-*-Base.

    Эталонное аудио обрезается до max_ref_sec (по умолчанию 15 с) —
    длинный reference ухудшает качество и может провоцировать зависания.
    """

    TARGET_SR = 48000
    MAX_REF_SEC = 15.0

    def __init__(self, lazy: bool = True):
        self.model = None
        self.voice_prompt = None
        self.sample_rate = self.TARGET_SR
        self.model_id = QWEN_CLONE_MODEL
        self.device = QWEN_TTS_DEVICE
        self.dtype_name = QWEN_TTS_DTYPE
        self.attn = QWEN_TTS_ATTN
        self.language = QWEN_TTS_LANGUAGE
        self.ref_audio = QWEN_CLONE_REF_AUDIO
        self.ref_text = QWEN_CLONE_REF_TEXT
        self.max_ref_sec = float(QWEN_CLONE_MAX_REF_SEC or self.MAX_REF_SEC)
        self.x_vector_only = bool(QWEN_CLONE_XVECTOR_ONLY)
        self._load_failed = False
        if not lazy:
            self._load_model()

    def _resolve_ref_path(self) -> Path:
        path = Path(self.ref_audio)
        if not path.is_absolute():
            path = BASE_DIR / path
        return path

    def _load_and_trim_ref(self, path: Path):
        """Читает эталон и обрезает до max_ref_sec секунд. Возвращает (path_or_array, sr).

        generate API принимает путь к файлу; если нужна обрезка — пишем
        временный trimmed wav рядом с эталоном.
        """
        import numpy as np
        import soundfile as sf

        audio, sr = sf.read(str(path), always_2d=False)
        audio = np.asarray(audio, dtype=np.float32)
        if audio.ndim > 1:
            audio = audio.mean(axis=-1)

        max_samples = int(self.max_ref_sec * sr)
        if audio.shape[0] > max_samples:
            audio = audio[:max_samples]
            logger.info(
                f"🦉 Ref audio обрезан до {self.max_ref_sec:.0f} с "
                f"({path.name}: было длиннее)"
            )
            trimmed = path.with_name(path.stem + f"_trim{int(self.max_ref_sec)}s.wav")
            sf.write(str(trimmed), audio, sr)
            return str(trimmed), sr

        duration = audio.shape[0] / float(sr)
        logger.info(f"🦉 Ref audio: {path.name}, {duration:.1f} с @ {sr} Hz (обрезка не нужна)")
        return str(path), sr

    def _load_model(self):
        try:
            import torch
            from qwen_tts import Qwen3TTSModel

            if self.device == "auto":
                device_map = "cuda:0" if torch.cuda.is_available() else "cpu"
            else:
                device_map = self.device

            dtype_map = {
                "bfloat16": torch.bfloat16,
                "float16": torch.float16,
                "float32": torch.float32,
            }
            dtype = dtype_map.get(self.dtype_name.lower(), torch.float32)

            kwargs = {"device_map": device_map, "dtype": dtype}
            attn = self.attn
            if attn and attn != "none" and "cuda" in str(device_map):
                if attn == "flash_attention_2":
                    try:
                        import flash_attn  # noqa: F401
                    except ImportError:
                        logger.warning("flash-attn нет — sdpa")
                        attn = "sdpa"
                kwargs["attn_implementation"] = attn

            logger.info(
                f"🦉 Загрузка QwenTTS Base (clone): {self.model_id} "
                f"({device_map}, {self.dtype_name})"
            )
            self.model = Qwen3TTSModel.from_pretrained(self.model_id, **kwargs)

            ref_path = self._resolve_ref_path()
            if not ref_path.is_file():
                raise FileNotFoundError(
                    f"Эталон не найден: {ref_path}. "
                    f"Положи wav в assets/soren_ref.wav или укажи tts.qwen.ref_audio"
                )

            ref_for_model, _sr = self._load_and_trim_ref(ref_path)
            self.voice_prompt = self.model.create_voice_clone_prompt(
                ref_audio=ref_for_model,
                ref_text=self.ref_text,
                x_vector_only_mode=self.x_vector_only,
            )
            logger.info(
                f"🦉 QwenTTS Clone готов. ref={ref_path.name}, "
                f"text={self.ref_text[:50]}..."
            )

        except ImportError as e:
            logger.error(f"qwen-tts не установлен: {e}")
            self.model = None
            self._load_failed = True
        except MemoryError:
            logger.error(
                "QwenTTS Clone: не хватило RAM. Нужно ~8+ ГБ свободно на CPU float32."
            )
            self.model = None
            self._load_failed = True
        except Exception as e:
            import traceback
            logger.error(f"Ошибка загрузки QwenTTS Clone: {type(e).__name__}: {e}")
            logger.error(traceback.format_exc())
            self.model = None
            self._load_failed = True

    def set_ref(self, ref_audio: str, ref_text: str = None):
        """Меняет эталон; сбрасывает prompt — пересоберётся при следующей загрузке/синтезе."""
        self.ref_audio = ref_audio
        if ref_text is not None:
            self.ref_text = ref_text
        self.voice_prompt = None
        # если модель уже в RAM — сразу пересоберём prompt
        if self.model is not None:
            try:
                ref_path = self._resolve_ref_path()
                ref_for_model, _ = self._load_and_trim_ref(ref_path)
                self.voice_prompt = self.model.create_voice_clone_prompt(
                    ref_audio=ref_for_model,
                    ref_text=self.ref_text,
                    x_vector_only_mode=self.x_vector_only,
                )
                logger.info(f"🦉 Clone ref обновлён: {ref_path.name}")
            except Exception as e:
                logger.error(f"Не удалось обновить ref: {e}")
                self.voice_prompt = None

    def synthesize(self, text: str, speaker: str = None) -> bytes:
        if self._load_failed:
            logger.error("QwenTTS Clone ранее не загрузился")
            return b""
        if self.model is None:
            logger.info("🦉 Ленивая загрузка QwenTTS Clone...")
            self._load_model()
            if self.model is None:
                return b""
        if self.voice_prompt is None:
            logger.error("QwenTTS Clone: нет voice_prompt (проверь ref_audio)")
            return b""
        if not text or not text.strip():
            return b""

        try:
            import numpy as np
            import librosa
            import traceback

            text_clean = text.strip()
            max_new = min(2048, max(256, 64 + len(text_clean) * 6))
            logger.info(
                f"🦉 QwenTTS clone generate: chars={len(text_clean)}, max_new_tokens={max_new}"
            )

            wavs, sr = self.model.generate_voice_clone(
                text=text_clean,
                language=self.language,
                voice_clone_prompt=self.voice_prompt,
                max_new_tokens=max_new,
                do_sample=True,
                temperature=0.9,
                top_k=50,
                top_p=1.0,
                repetition_penalty=1.05,
            )

            if not wavs or wavs[0] is None:
                logger.error("QwenTTS Clone: пустой wavs")
                return b""

            audio = wavs[0]
            if hasattr(audio, "numpy"):
                audio = audio.numpy()
            audio = np.asarray(audio, dtype=np.float32).reshape(-1)
            if audio.size == 0:
                return b""

            peak = float(np.max(np.abs(audio)))
            if peak < 1e-5:
                logger.error(f"QwenTTS Clone: тишина (peak={peak:.2e})")
                return b""

            if int(sr) != self.TARGET_SR:
                audio = librosa.resample(audio, orig_sr=int(sr), target_sr=self.TARGET_SR)

            audio = audio / peak * 32767.0
            audio_int16 = audio.astype(np.int16)
            logger.info(
                f"🦉 QwenTTS Clone OK: {len(audio_int16)/self.TARGET_SR:.2f}s @ {self.TARGET_SR} Hz"
            )
            return audio_int16.tobytes()

        except Exception as e:
            import traceback
            logger.error(f"Ошибка QwenTTS Clone synthesize: {type(e).__name__}: {e}")
            logger.error(traceback.format_exc())
            return b""

    def synthesize_to_wav(self, text: str, output_path: Path, speaker: str = None) -> Path:
        import wave
        pcm = self.synthesize(text, speaker)
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with wave.open(str(output_path), "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(self.TARGET_SR)
            wf.writeframes(pcm)
        return output_path

    def get_available_speakers(self) -> list:
        return ["clone"]


class TTSEngine:
    """Универсальный TTS движок с переключением local / cloud / qwen"""

    SUPPORTED_MODES = ("local", "cloud", "qwen", "qwen_clone")

    def __init__(self):
        self.mode = TTS_MODE if TTS_MODE in self.SUPPORTED_MODES else "local"
        self.local_engine = None
        self.cloud_engine = None
        self.qwen_engine = None
        self.qwen_clone_engine = None
        self.local_speaker = SILERO_SPEAKER
        self.cloud_speaker = FREETTS_VOICE
        self._cloud_down_until = 0.0

        if self.mode == "cloud":
            self.cloud_engine = FreeTTSEngine()
            logger.info("☁️ TTS режим: ОБЛАЧНЫЙ (FreeTTS / edge-tts)")
        elif self.mode == "qwen":
            self.qwen_engine = QwenTTSEngine(lazy=True)
            logger.info("🦉 TTS режим: QWEN VoiceDesign (ленивая загрузка)")
        elif self.mode == "qwen_clone":
            self.qwen_clone_engine = QwenCloneTTSEngine(lazy=True)
            logger.info("🦉 TTS режим: QWEN Clone (ленивая загрузка, ref ≤15с)")
        else:
            self.local_engine = LocalTTSEngine()
            logger.info("💻 TTS режим: ЛОКАЛЬНЫЙ (Silero)")

    def set_mode(self, mode: str):
        """Переключает режим TTS (local / cloud / qwen)"""
        if mode not in self.SUPPORTED_MODES:
            logger.warning(f"Неверный режим TTS: {mode}. Используем 'local'")
            mode = "local"

        self.mode = mode
        if mode == "cloud":
            if self.cloud_engine is None:
                self.cloud_engine = FreeTTSEngine()
                self.cloud_engine.voice = self.cloud_speaker
            self.local_engine = None
            self.qwen_engine = None
            self.qwen_clone_engine = None
            logger.info("☁️ TTS переключён на ОБЛАЧНЫЙ (FreeTTS)")
        elif mode == "qwen":
            if self.qwen_engine is None:
                self.qwen_engine = QwenTTSEngine(lazy=True)
            self.local_engine = None
            self.cloud_engine = None
            self.qwen_clone_engine = None
            logger.info("🦉 TTS переключён на QWEN VoiceDesign (ленивая загрузка)")
        elif mode == "qwen_clone":
            if self.qwen_clone_engine is None:
                self.qwen_clone_engine = QwenCloneTTSEngine(lazy=True)
            self.local_engine = None
            self.cloud_engine = None
            self.qwen_engine = None
            logger.info("🦉 TTS переключён на QWEN Clone (ref ≤15с)")
        else:
            if self.local_engine is None:
                self.local_engine = LocalTTSEngine()
                self.local_engine.default_speaker = self.local_speaker
            self.cloud_engine = None
            self.qwen_engine = None
            self.qwen_clone_engine = None
            logger.info("💻 TTS переключён на ЛОКАЛЬНЫЙ (Silero)")

    def get_mode(self) -> str:
        return self.mode

    def synthesize_to_wav(self, text: str, output_path, speaker: str = None):
        """Синтез в WAV (кэш quick_answers, офлайн-генерация)."""
        import wave
        from pathlib import Path as _P
        pcm = self.synthesize(text, speaker)
        output_path = _P(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        sr = 48000
        if self.mode == "qwen" and self.qwen_engine:
            sr = int(getattr(self.qwen_engine, "TARGET_SR", sr))
        elif self.mode == "qwen_clone" and self.qwen_clone_engine:
            sr = int(getattr(self.qwen_clone_engine, "TARGET_SR", sr))
        elif self.mode == "local" and self.local_engine:
            sr = int(getattr(self.local_engine, "sample_rate", sr) or sr)
        with wave.open(str(output_path), "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(sr)
            wf.writeframes(pcm or b"")
        return output_path

    def get_current_speaker(self) -> str:
        if self.mode == "cloud":
            return self.cloud_speaker
        if self.mode == "qwen":
            return "voice_design"
        if self.mode == "qwen_clone":
            return "voice_clone"
        return self.local_speaker

    def set_speaker(self, speaker: str):
        """Меняет голос для текущего режима.
        Для qwen-режима speaker трактуется как новый instruct (текстовое описание голоса)."""
        if self.mode == "cloud":
            self.cloud_speaker = speaker
            if self.cloud_engine:
                self.cloud_engine.voice = speaker
            logger.info(f"☁️ Голос TTS (облако) → {speaker}")
        elif self.mode == "qwen":
            if self.qwen_engine:
                self.qwen_engine.set_instruct(speaker)
            logger.info(f"🦉 QwenTTS instruct → {speaker[:80]}...")
        else:
            self.local_speaker = speaker
            if self.local_engine:
                self.local_engine.default_speaker = speaker
            logger.info(f"💻 Голос TTS (локально) → {speaker}")

    def set_instruct(self, instruct: str):
        """Явно меняет instruct для QwenTTS (удобно из панели / API)."""
        if self.qwen_engine is None and self.mode != "qwen":
            self.qwen_engine = QwenTTSEngine()
        if self.qwen_engine:
            self.qwen_engine.set_instruct(instruct)

    CLOUD_RETRY_PAUSE_SEC = 300  # сколько не трогать облако после неудачи

    def _cloud_available(self) -> bool:
        return time.monotonic() >= self._cloud_down_until

    def _mark_cloud_down(self):
        was_up = self._cloud_available()
        self._cloud_down_until = time.monotonic() + self.CLOUD_RETRY_PAUSE_SEC
        if was_up:
            logger.warning(
                f"Облачный TTS недоступен — следующие {self.CLOUD_RETRY_PAUSE_SEC // 60} мин "
                f"озвучиваю локальным Silero (потом попробую облако снова)"
            )

    def _get_local_fallback(self) -> "LocalTTSEngine":
        """Ленивая инициализация локального Silero — грузится только когда реально
        понадобился запасной вариант (облако недоступно/упало)."""
        if self.local_engine is None:
            logger.info("💻 Инициализирую локальный Silero как запасной TTS...")
            self.local_engine = LocalTTSEngine()
            self.local_engine.default_speaker = self.local_speaker
        return self.local_engine

    def synthesize(self, text: str, speaker: str = None) -> bytes:
        if self.mode == "qwen" and self.qwen_engine:
            return self.qwen_engine.synthesize(text, speaker)

        if self.mode == "qwen_clone" and self.qwen_clone_engine:
            return self.qwen_clone_engine.synthesize(text, speaker)

        if self.mode == "cloud" and self.cloud_engine:
            if self._cloud_available():
                audio = self.cloud_engine.synthesize(text)
                if audio:
                    return audio
                self._mark_cloud_down()
            return self._get_local_fallback().synthesize(text, speaker)

        if self.local_engine:
            return self.local_engine.synthesize(text, speaker)

        logger.error("TTS движок не инициализирован")
        return b""

    def synthesize_to_wav(self, text: str, output_path: Path, speaker: str = None) -> Path:
        if self.mode == "qwen" and self.qwen_engine:
            return self.qwen_engine.synthesize_to_wav(text, output_path, speaker)

        if self.mode == "cloud" and self.cloud_engine:
            if self._cloud_available():
                wav_path = self.cloud_engine.synthesize_to_wav(text, output_path)
                if wav_path:
                    return wav_path
                self._mark_cloud_down()
            return self._get_local_fallback().synthesize_to_wav(text, output_path, speaker)

        if self.local_engine:
            return self.local_engine.synthesize_to_wav(text, output_path, speaker)

        return None

    def get_available_speakers(self) -> list:
        if self.mode == "qwen" and self.qwen_engine:
            return self.qwen_engine.get_available_speakers()
        if self.mode == "cloud" and self.cloud_engine:
            return self.cloud_engine.get_available_speakers()
        if self.local_engine:
            return self.local_engine.get_available_speakers()
        return []
