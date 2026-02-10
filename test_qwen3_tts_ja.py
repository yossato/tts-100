"""Qwen3-TTS Japanese test script using mlx-audio"""

import soundfile as sf
from mlx_audio.tts.utils import load_model

print("Loading model...")
model = load_model("mlx-community/Qwen3-TTS-12Hz-1.7B-VoiceDesign-bf16")

print("Generating Japanese speech...")
results = list(model.generate_voice_design(
    text="こんにちは！これはQwen3テキスト読み上げシステムのテストです。Apple Siliconで動いています。",
    language="Chinese",
    instruct="温かみのある落ち着いた大人の男性の声で、はっきりとした発音で話す。",
))

audio = results[0].audio
sample_rate = results[0].sample_rate

output_path = "output_japanese.wav"
sf.write(output_path, audio, sample_rate)
print(f"Saved to {output_path}")
print(f"Sample rate: {sample_rate}, Duration: {len(audio) / sample_rate:.2f}s")
