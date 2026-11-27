#!/usr/bin/env python3
"""
Озвучивает character/quick_answers.json через TTS (qwen_clone).

В записи quick_answers можно указать эталон голоса:
  {
    "id": "hello",
    "voice_ref": "assets/soren_ref.wav",
    "voice_ref_text": "Я Сорен, страж Великого Древа.",
    "triggers": [...],
    "responses": [
      {
        "text": "...",
        "audio": "cache/hello_1.wav",
        "voice_ref": "assets/soren_soft.wav",      # опционально на ответ
        "voice_ref_text": "Добро пожаловать."
      }
    ]
  }

Приоритет эталона: response → entry → config.yaml (tts.qwen.ref_audio).
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
import wave
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


def iter_responses(entry: dict):
    """Единый формат: список (index, response_dict)."""
    if entry.get("responses"):
        for i, resp in enumerate(entry["responses"], 1):
            yield i, resp
    elif entry.get("response"):
        # старый формат: одно поле response + audio на верхнем уровне
        yield 1, {
            "text": entry.get("response"),
            "audio": entry.get("audio"),
            "emotion": entry.get("emotion"),
            "voice_ref": entry.get("voice_ref"),
            "voice_ref_text": entry.get("voice_ref_text"),
        }


def resolve_ref(entry: dict, resp: dict, default_audio: str, default_text: str):
    audio = (
        resp.get("voice_ref")
        or entry.get("voice_ref")
        or entry.get("ref_audio")
        or default_audio
    )
    text = (
        resp.get("voice_ref_text")
        or entry.get("voice_ref_text")
        or entry.get("ref_text")
        or default_text
    )
    return audio, text


def main() -> None:
    ap = argparse.ArgumentParser(description="Сборка WAV-кэша quick_answers")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--only", default=None)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--json", default=str(ROOT / "character" / "quick_answers.json"))
    args = ap.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
        stream=sys.stdout,
    )

    from config.settings import (
        TTS_MODE,
        QWEN_CLONE_REF_AUDIO,
        QWEN_CLONE_REF_TEXT,
        QWEN_CLONE_MODEL,
        BASE_DIR,
    )

    qa_path = Path(args.json)
    data = json.loads(qa_path.read_text(encoding="utf-8"))
    if not isinstance(data, list):
        raise SystemExit("quick_answers.json: нужен список")

    print(f"TTS mode: {TTS_MODE}")
    print(f"Records:  {len(data)}")
    print(f"Default clone model: {QWEN_CLONE_MODEL}")
    print(f"Default ref: {QWEN_CLONE_REF_AUDIO!r}")
    print(f"Default ref_text: {QWEN_CLONE_REF_TEXT!r}")

    if args.dry_run:
        for entry in data:
            if args.only and entry.get("id") != args.only:
                continue
            for i, resp in iter_responses(entry):
                text = (resp.get("text") or "").strip()
                audio = resp.get("audio") or f"cache/{entry.get('id')}_{i}.wav"
                ra, rt = resolve_ref(
                    entry, resp, QWEN_CLONE_REF_AUDIO, QWEN_CLONE_REF_TEXT
                )
                print(f"  [{entry.get('id')}] {audio}")
                print(f"      text: {text[:60]!r}")
                print(f"      voice_ref: {ra}")
                print(f"      voice_ref_text: {rt[:50]!r}...")
        return

    default_ref = Path(QWEN_CLONE_REF_AUDIO)
    if not default_ref.is_absolute():
        default_ref = BASE_DIR / default_ref

    from modules.tts import TTSEngine

    tts = TTSEngine()
    if tts.get_mode() != "qwen_clone":
        print(
            f"[warn] mode={tts.get_mode()!r}. Для клона: tts.mode: \"qwen_clone\""
        )

    eng = getattr(tts, "qwen_clone_engine", None)
    if tts.get_mode() == "qwen_clone":
        if eng is None:
            raise SystemExit("qwen_clone_engine не создан")
        print("Прогрев Qwen Clone...", flush=True)
        if eng.model is None and not getattr(eng, "_load_failed", False):
            eng._load_model()
        if eng.model is None:
            raise SystemExit("Модель не загрузилась — см. ERROR выше")
        print("Модель готова.", flush=True)

    cache_dir = ROOT / "character" / "cache"
    cache_dir.mkdir(parents=True, exist_ok=True)

    sr = 48000
    if eng is not None:
        sr = int(getattr(eng, "TARGET_SR", 48000))

    done = skipped = failed = 0
    current_ref_key = None  # (path, text) уже применённый set_ref

    for entry in data:
        eid = entry.get("id") or "unknown"
        if args.only and eid != args.only:
            continue

        for i, resp in iter_responses(entry):
            text = (resp.get("text") or "").strip()
            if not text:
                skipped += 1
                continue

            rel = str(resp.get("audio") or f"cache/{eid}_{i}.wav").replace("\\", "/")
            if rel.startswith("cache/"):
                out = ROOT / "character" / rel
            else:
                out = cache_dir / Path(rel).name
                rel = f"cache/{out.name}"
            out.parent.mkdir(parents=True, exist_ok=True)

            if out.is_file() and out.stat().st_size > 44 and not args.force:
                print(f"[exists] {rel}")
                skipped += 1
                continue

            ref_audio, ref_text = resolve_ref(
                entry, resp, QWEN_CLONE_REF_AUDIO, QWEN_CLONE_REF_TEXT
            )
            ref_path = Path(ref_audio)
            if not ref_path.is_absolute():
                ref_path = BASE_DIR / ref_path

            if tts.get_mode() == "qwen_clone":
                if not ref_path.is_file():
                    print(f"[FAIL] {rel}: эталон не найден: {ref_path}")
                    failed += 1
                    continue
                key = (str(ref_path.resolve()), ref_text or "")
                if key != current_ref_key and eng is not None:
                    print(f"[ref] → {ref_path.name} | {ref_text[:40]!r}...", flush=True)
                    eng.set_ref(str(ref_path), ref_text)
                    current_ref_key = key
                    if eng.voice_prompt is None:
                        print(f"  FAIL: voice_prompt не собран")
                        failed += 1
                        continue

            print(f"[gen] {rel} ← {text[:60]!r}", flush=True)
            try:
                pcm = tts.synthesize(text)
            except Exception as e:
                print(f"  ERROR: {type(e).__name__}: {e}")
                logging.exception("synthesize")
                failed += 1
                continue

            if not pcm or len(pcm) < 100:
                print(f"  FAIL empty PCM (len={0 if not pcm else len(pcm)})")
                failed += 1
                continue

            with wave.open(str(out), "wb") as wf:
                wf.setnchannels(1)
                wf.setsampwidth(2)
                wf.setframerate(sr)
                wf.writeframes(pcm)

            # сохраняем пути эталона в json для прозрачности
            resp["audio"] = rel
            if entry.get("responses"):
                resp["voice_ref"] = str(Path(ref_audio).as_posix())
                if ref_text:
                    resp["voice_ref_text"] = ref_text
            else:
                entry["audio"] = rel
                entry["voice_ref"] = str(Path(ref_audio).as_posix())
                if ref_text:
                    entry["voice_ref_text"] = ref_text

            done += 1
            print(f"  OK {out.stat().st_size} bytes, {len(pcm)/2/sr:.2f}s")

    qa_path.write_text(
        json.dumps(data, ensure_ascii=False, indent=4) + "\n", encoding="utf-8"
    )
    print(f"\nГотово: ok={done}, skip={skipped}, fail={failed}")
    print(f"Кэш: {cache_dir}")
    if failed:
        sys.exit(1)


if __name__ == "__main__":
    main()
