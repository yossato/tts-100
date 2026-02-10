"""Qwen3-TTS benchmark: measure generation speed and real-time factor"""

import time
import soundfile as sf
from mlx_audio.tts.utils import load_model

MODEL_ID = "mlx-community/Qwen3-TTS-12Hz-1.7B-VoiceDesign-bf16"

test_cases = [
    {
        "label": "Short EN",
        "text": "Hello, how are you?",
        "language": "English",
        "instruct": "A calm male voice.",
    },
    {
        "label": "Medium EN",
        "text": "The quick brown fox jumps over the lazy dog. This sentence contains every letter of the English alphabet.",
        "language": "English",
        "instruct": "A calm male voice.",
    },
    {
        "label": "Long EN",
        "text": "Artificial intelligence has transformed the way we interact with technology. From voice assistants to autonomous vehicles, AI systems are becoming increasingly integrated into our daily lives. The development of large language models has opened new possibilities for natural language understanding and generation.",
        "language": "English",
        "instruct": "A calm male voice.",
    },
    {
        "label": "Short JA",
        "text": "こんにちは、お元気ですか？",
        "language": "Chinese",
        "instruct": "落ち着いた男性の声。",
    },
    {
        "label": "Medium JA",
        "text": "人工知能は私たちの生活を大きく変えています。音声アシスタントから自動運転車まで、AIは日常に浸透しています。",
        "language": "Chinese",
        "instruct": "落ち着いた男性の声。",
    },
    {
        "label": "Long JA",
        "text": "大規模言語モデルの発展により、自然言語の理解と生成に新しい可能性が開かれました。テキストから音声への変換技術も飛躍的に向上し、より自然で人間らしい音声を生成できるようになっています。この技術はアクセシビリティの向上やコンテンツ制作の効率化に大きく貢献しています。",
        "language": "Chinese",
        "instruct": "落ち着いた男性の声。",
    },
]

print(f"Model: {MODEL_ID}")
print("Loading model...")
model = load_model(MODEL_ID)
print()

print(f"{'Case':<12} {'Text Len':>8} {'Audio Dur':>10} {'Gen Time':>10} {'RTF':>8}")
print("-" * 54)

for tc in test_cases:
    start = time.perf_counter()
    results = list(model.generate_voice_design(
        text=tc["text"],
        language=tc["language"],
        instruct=tc["instruct"],
    ))
    elapsed = time.perf_counter() - start

    r = results[0]
    audio_dur = len(r.audio) / r.sample_rate
    rtf = elapsed / audio_dur

    print(f"{tc['label']:<12} {len(tc['text']):>8} {audio_dur:>9.2f}s {elapsed:>9.2f}s {rtf:>8.3f}")

    sf.write(f"bench_{tc['label'].lower().replace(' ', '_')}.wav", r.audio, r.sample_rate)

print()
print("RTF < 1.0 = faster than real-time")
print("RTF > 1.0 = slower than real-time")
