"""
qwen_clone_configurable.py — клонирование Qwen3-TTS Base с гибкой настройкой голоса.

Примеры:
  python qwen_clone_configurable.py
  python qwen_clone_configurable.py --ref assets/soren_ref.wav --ref-text "Я Сорен..."
  python qwen_clone_configurable.py --profile soren --say "Добро пожаловать."
  python qwen_clone_configurable.py --list-profiles
  python qwen_clone_configurable.py --config voices.yaml --profile soren_soft

voices.yaml (опционально):
  active: soren
  max_ref_sec: 15
  model: Qwen/Qwen3-TTS-12Hz-0.6B-Base
  device: cpu
  dtype: float32
  language: Russian
  voices:
    soren:
      ref_audio: assets/soren_ref.wav
      ref_text: "Я Сорен, страж Великого Древа."
      x_vector_only: false
    soren_soft:
      ref_audio: assets/soren_soft.wav
      ref_text: "Добро пожаловать. Рад тебя видеть."
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
import torch

# --- defaults ---
DEFAULT_MODEL = "Qwen/Qwen3-TTS-12Hz-0.6B-Base"
DEFAULT_MAX_REF_SEC = 16.0
DEFAULT_VOICES = {
    "soren": {
        "ref_audio": "assets/soren_ref.wav",
        "ref_text": "Когда воцарился мир, пришло время праздновать. И маленькие совы которых судьба и шторм привели к древу, теперь стояли перед королём и королевой как юные стражи.",
        "x_vector_only": False,
    },
}


def load_yaml_config(path: Path) -> dict[str, Any]:
    try:
        import yaml
    except ImportError:
        print("[warn] PyYAML не установлен — pip install pyyaml. Игнор --config.")
        return {}
    with path.open(encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    if not isinstance(data, dict):
        raise SystemExit(f"Конфиг {path} должен быть словарём")
    return data


def trim_ref_audio(path: Path, max_sec: float) -> tuple[Path, float, float]:
    """Обрезает эталон до max_sec. Возвращает (path, sr, duration_sec)."""
    audio, sr = sf.read(str(path), always_2d=False)
    audio = np.asarray(audio, dtype=np.float32)
    if audio.ndim > 1:
        audio = audio.mean(axis=-1)

    duration = len(audio) / float(sr)
    max_samples = int(max_sec * sr)

    if len(audio) <= max_samples:
        print(f"[ref] {path}: {duration:.2f}s @ {sr} Hz — без обрезки")
        return path, float(sr), duration

    audio = audio[:max_samples]
    out = path.with_name(f"{path.stem}_trim{int(max_sec)}s.wav")
    sf.write(str(out), audio, sr)
    print(f"[ref] {path.name}: {duration:.2f}s → {max_sec:.0f}s → {out.name}")
    return out, float(sr), float(max_sec)


def resolve_settings(args: argparse.Namespace) -> dict[str, Any]:
    """Сводит CLI + YAML + defaults в один dict настроек."""
    cfg: dict[str, Any] = {}
    if args.config:
        cfg_path = Path(args.config)
        if not cfg_path.is_file():
            raise SystemExit(f"Нет файла конфига: {cfg_path}")
        cfg = load_yaml_config(cfg_path)

    voices = dict(DEFAULT_VOICES)
    if isinstance(cfg.get("voices"), dict):
        voices.update(cfg["voices"])

    profile_name = args.profile or cfg.get("active") or "soren"
    if profile_name not in voices:
        known = ", ".join(sorted(voices)) or "(пусто)"
        raise SystemExit(f"Профиль '{profile_name}' не найден. Доступны: {known}")

    prof = dict(voices[profile_name])

    # CLI перекрывает профиль и yaml
    ref_audio = args.ref or prof.get("ref_audio")
    ref_text = args.ref_text if args.ref_text is not None else prof.get("ref_text", "")
    x_vector = (
        args.x_vector_only
        if args.x_vector_only
        else bool(prof.get("x_vector_only", False))
    )

    settings = {
        "profile": profile_name,
        "ref_audio": ref_audio,
        "ref_text": ref_text,
        "x_vector_only": x_vector,
        "max_ref_sec": float(args.max_sec if args.max_sec is not None else cfg.get("max_ref_sec", DEFAULT_MAX_REF_SEC)),
        "model": args.model or cfg.get("model", DEFAULT_MODEL),
        "device": args.device or cfg.get("device", "cpu"),
        "dtype": args.dtype or cfg.get("dtype", "float32"),
        "language": args.language or cfg.get("language", "Russian"),
        "say": args.say,
        "out": args.out,
        "max_new_tokens": args.max_new_tokens,
        "voices": voices,
    }
    return settings


def print_profiles(voices: dict) -> None:
    print("Доступные профили голоса:")
    for name, p in voices.items():
        print(f"  [{name}]")
        print(f"    ref_audio : {p.get('ref_audio')}")
        print(f"    ref_text  : {p.get('ref_text')}")
        print(f"    x_vector  : {p.get('x_vector_only', False)}")


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Qwen3-TTS Base: клон с настраиваемым голосом (профиль / CLI / YAML)"
    )
    ap.add_argument("--config", "-c", help="YAML с профилями (voices.yaml)")
    ap.add_argument("--profile", "-p", help="Имя профиля голоса")
    ap.add_argument("--list-profiles", action="store_true", help="Показать профили и выйти")
    ap.add_argument("--ref", help="Путь к эталонному wav (перекрывает профиль)")
    ap.add_argument("--ref-text", help="Дословный текст эталона")
    ap.add_argument(
        "--say",
        default="Привет. Я Сорен, страж Великого Древа. Добро пожаловать.",
        help="Текст для синтеза",
    )
    ap.add_argument("--out", default="test_clone_out.wav", help="Выходной wav")
    ap.add_argument("--max-sec", type=float, default=None, help="Обрезка эталона, сек (default 15)")
    ap.add_argument("--model", default=None, help=f"Чекпоинт Base (default {DEFAULT_MODEL})")
    ap.add_argument("--device", default=None, help="cpu | cuda:0")
    ap.add_argument("--dtype", default=None, choices=["float32", "float16", "bfloat16"])
    ap.add_argument("--language", default=None)
    ap.add_argument("--max-new-tokens", type=int, default=512)
    ap.add_argument("--x-vector-only", action="store_true", help="Только x-vector, без ICL")
    args = ap.parse_args()

    # list only
    if args.list_profiles:
        cfg = load_yaml_config(Path(args.config)) if args.config else {}
        voices = dict(DEFAULT_VOICES)
        if isinstance(cfg.get("voices"), dict):
            voices.update(cfg["voices"])
        print_profiles(voices)
        return

    s = resolve_settings(args)

    print("=== Настройки клона ===")
    for k in (
        "profile", "ref_audio", "ref_text", "max_ref_sec", "x_vector_only",
        "model", "device", "dtype", "language", "say", "out",
    ):
        print(f"  {k}: {s[k]!r}")
    print("=======================", flush=True)

    ref_path = Path(s["ref_audio"] or "")
    if not ref_path.is_file():
        raise SystemExit(
            f"Эталон не найден: {ref_path.resolve()}\n"
            f"Положи wav или укажи --ref / профиль в YAML"
        )
    if not (s["ref_text"] or "").strip() and not s["x_vector_only"]:
        print("[warn] ref_text пустой — лучше указать дословную расшифровку эталона")

    # 1) trim
    ref_for_model, _sr, _dur = trim_ref_audio(ref_path, s["max_ref_sec"])

    # 2) model
    dtype_map = {
        "float32": torch.float32,
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
    }
    dtype = dtype_map.get(str(s["dtype"]).lower(), torch.float32)

    print(f"[model] {s['model']} on {s['device']} ({s['dtype']})...", flush=True)
    from qwen_tts import Qwen3TTSModel

    model = Qwen3TTSModel.from_pretrained(
        s["model"],
        device_map=s["device"],
        dtype=dtype,
    )

    # 3) prompt
    print(f"[clone] prompt x_vector_only={s['x_vector_only']}", flush=True)
    prompt = model.create_voice_clone_prompt(
        ref_audio=str(ref_for_model),
        ref_text=s["ref_text"] or "",
        x_vector_only_mode=bool(s["x_vector_only"]),
    )

    # 4) generate
    print(f"[gen] {s['say']!r}", flush=True)
    wavs, sr = model.generate_voice_clone(
        text=s["say"],
        language=s["language"],
        voice_clone_prompt=prompt,
        max_new_tokens=s["max_new_tokens"],
    )

    audio = np.asarray(wavs[0], dtype=np.float32).reshape(-1)
    out = Path(s["out"])
    sf.write(str(out), audio, sr)
    print(f"[ok] {out.resolve()}  {len(audio)/sr:.2f}s @ {sr} Hz")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        sys.exit(130)
