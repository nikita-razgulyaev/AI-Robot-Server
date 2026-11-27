"""
qwen_clone_test.py — клонирование голоса Qwen3-TTS Base с обрезкой ref до 15 с.

Использование:
  python qwen_clone_test.py
  python qwen_clone_test.py --ref assets/soren_ref.wav --text "Я Сорен, страж Великого Древа."
  python qwen_clone_test.py --ref long.wav --max-sec 15 --out clone.wav

На CPU без CUDA: device=cpu, dtype=float32 (медленно, но работает).
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import soundfile as sf
import torch


def trim_ref_audio(path: Path, max_sec: float) -> tuple[Path, float]:
    """Читает wav, обрезает до max_sec, при необходимости пишет *_trimNs.wav.
    Возвращает (путь_для_модели, sample_rate).
    """
    audio, sr = sf.read(str(path), always_2d=False)
    audio = np.asarray(audio, dtype=np.float32)
    if audio.ndim > 1:
        audio = audio.mean(axis=-1)

    duration = len(audio) / float(sr)
    max_samples = int(max_sec * sr)

    if len(audio) <= max_samples:
        print(f"[ref] {path.name}: {duration:.2f}s @ {sr} Hz — обрезка не нужна")
        return path, float(sr)

    audio = audio[:max_samples]
    out = path.with_name(f"{path.stem}_trim{int(max_sec)}s.wav")
    sf.write(str(out), audio, sr)
    print(f"[ref] {path.name}: {duration:.2f}s → обрезано до {max_sec:.0f}s → {out.name}")
    return out, float(sr)


def main() -> None:
    ap = argparse.ArgumentParser(description="Qwen3-TTS Base voice clone test (trim ref ≤15s)")
    ap.add_argument("--ref", default="assets/soren_ref.wav", help="Эталонное аудио (wav)")
    ap.add_argument(
        "--text",
        default="Когда воцарился мир, пришло время праздновать. И маленькие совы которых судьба и шторм привели к древу, теперь стояли перед королём и королевой как юные стражи.",
        help="Дословная расшифровка эталона",
    )
    ap.add_argument(
        "--say",
        default="Привет. Я Сорен, страж Великого Древа. Добро пожаловать на Га'Хуул",
        help="Текст для синтеза клоном",
    )
    ap.add_argument("--language", default="Russian")
    ap.add_argument("--max-sec", type=float, default=16, help="Макс. длина ref (сек)")
    ap.add_argument("--out", default="test_soren_clone.wav", help="Выходной wav")
    ap.add_argument(
        "--model",
        default="Qwen/Qwen3-TTS-12Hz-0.6B-Base",
        help="Чекпоинт Base (клон)",
    )
    ap.add_argument("--device", default="cpu", help="cpu | cuda:0")
    ap.add_argument("--dtype", default="float32", choices=["float32", "float16", "bfloat16"])
    ap.add_argument("--max-new-tokens", type=int, default=512)
    ap.add_argument(
        "--x-vector-only",
        action="store_true",
        help="Только x-vector (без ICL по ref_text)",
    )
    args = ap.parse_args()

    ref_path = Path(args.ref)
    if not ref_path.is_file():
        raise SystemExit(
            f"Эталон не найден: {ref_path.resolve()}\n"
            f"Положи wav и укажи --ref, либо создай assets/soren_ref.wav"
        )

    # 1) Обрезка
    ref_for_model, ref_sr = trim_ref_audio(ref_path, args.max_sec)

    # 2) Модель
    dtype_map = {
        "float32": torch.float32,
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
    }
    dtype = dtype_map[args.dtype]

    print(f"[model] loading {args.model} on {args.device} ({args.dtype})...")
    from qwen_tts import Qwen3TTSModel

    model = Qwen3TTSModel.from_pretrained(
        args.model,
        device_map=args.device,
        dtype=dtype,
    )

    # 3) Prompt клона
    print(f"[clone] create_voice_clone_prompt (x_vector_only={args.x_vector_only})")
    prompt = model.create_voice_clone_prompt(
        ref_audio=str(ref_for_model),
        ref_text=args.text,
        x_vector_only_mode=args.x_vector_only,
    )

    # 4) Синтез
    print(f"[gen] say={args.say!r}")
    wavs, sr = model.generate_voice_clone(
        text=args.say,
        language=args.language,
        voice_clone_prompt=prompt,
        max_new_tokens=args.max_new_tokens,
    )

    audio = np.asarray(wavs[0], dtype=np.float32).reshape(-1)
    out = Path(args.out)
    sf.write(str(out), audio, sr)
    print(f"[ok] {out.resolve()}  {len(audio)/sr:.2f}s @ {sr} Hz")


if __name__ == "__main__":
    main()