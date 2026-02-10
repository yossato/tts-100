"""Qwen3-TTS voice cloning demo"""

import soundfile as sf
from mlx_audio.tts.utils import load_model

MODEL_ID = "mlx-community/Qwen3-TTS-12Hz-1.7B-Base-bf16"

REF_AUDIO = "japanese-voice-sample.wav"
REF_TEXT = "こんにちは太郎です。声のクローンのテストをします。私の声でいろんな物語を再生したいです。"

texts = [
    "むかしむかし、あるところにおじいさんとおばあさんが住んでいました。おじいさんは山へ芝刈りに、おばあさんは川へ洗濯に行きました。",
    "ある日、おばあさんが川で洗濯をしていると、大きな桃がどんぶらこどんぶらこと流れてきました。",
    "The quick brown fox jumps over the lazy dog. This is a voice cloning test in English using a Japanese voice sample.",
]

print(f"Model: {MODEL_ID}")
print(f"Reference audio: {REF_AUDIO}")
print("Loading model...")
model = load_model(MODEL_ID)

for i, text in enumerate(texts):
    print(f"\n[{i+1}/{len(texts)}] Generating: {text[:40]}...")
    results = list(model.generate(
        text=text,
        ref_audio=REF_AUDIO,
        ref_text=REF_TEXT,
    ))

    audio = results[0].audio
    sample_rate = results[0].sample_rate
    duration = len(audio) / sample_rate
    output_path = f"clone_output_{i+1}.wav"
    sf.write(output_path, audio, sample_rate)
    print(f"  Saved to {output_path} ({duration:.2f}s)")

print("\nDone!")
