import torch
import soundfile as sf
from qwen_tts import Qwen3TTSModel

model = Qwen3TTSModel.from_pretrained(
    "Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign",
    device_map="cpu",          # не cuda:0
    dtype=torch.float32,       # на CPU надёжнее float32
    # attn_implementation не указывай — на CPU не нужен
)

wavs, sr = model.generate_voice_design(
    text="Привет. Я Сорен, страж Великого Древа.",
    language="Russian",
    instruct="Native Russian speech. A calm, young male voice of medium timbre.",
    max_new_tokens=512,
)
sf.write("test_soren.wav", wavs[0], sr)
print("OK", round(len(wavs[0]) / sr, 2), "sec @", sr, "Hz")