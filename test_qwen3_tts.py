"""Qwen3-TTS test script using mlx-audio"""

import soundfile as sf
from mlx_audio.tts.utils import load_model

# VoiceDesign mode - no reference audio needed
# Creates a voice from a text description
print("Loading model...")
model = load_model("mlx-community/Qwen3-TTS-12Hz-1.7B-VoiceDesign-bf16")

print("Generating speech...")
results = list(model.generate_voice_design(
    text="Hello! This is a test of the Qwen 3 text to speech system running on Apple Silicon with MLX.",
    language="English",
    instruct="A warm, friendly adult male voice with a moderate pace and clear articulation.",
))

audio = results[0].audio
sample_rate = results[0].sample_rate

output_path = "output_voice_design.wav"
sf.write(output_path, audio, sample_rate)
print(f"Saved to {output_path}")
print(f"Sample rate: {sample_rate}, Duration: {len(audio) / sample_rate:.2f}s")
