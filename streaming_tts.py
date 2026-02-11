"""Qwen3-TTS streaming playback demo (gapless via OutputStream)"""

import queue
import threading

import numpy as np
import sounddevice as sd
import soundfile as sf
from mlx_audio.tts.utils import load_model

MODEL_ID = "mlx-community/Qwen3-TTS-12Hz-0.6B-CustomVoice-bf16"
# MODEL_ID = "mlx-community/Qwen3-TTS-12Hz-1.7B-CustomVoice-bf16"

SAMPLE_RATE = 24000

# Number of chunks to buffer before starting playback
PREFILL_CHUNKS = 2


def play_worker(audio_queue: queue.Queue, start_event: threading.Event):
    """Playback thread: use a single OutputStream for gapless playback."""
    start_event.wait()

    with sd.OutputStream(samplerate=SAMPLE_RATE, channels=1, dtype="float32") as stream:
        while True:
            chunk = audio_queue.get()
            if chunk is None:
                break
            # Reshape to (N, 1) for mono OutputStream
            stream.write(chunk.reshape(-1, 1))


print("Loading model...")
model = load_model(MODEL_ID)

text = "人工知能は私たちの生活を大きく変えています。音声アシスタントから自動運転車まで、AIは日常に浸透しています。この音声はストリーミングでリアルタイムに再生されています。"

print(f"Streaming playback: {text}")
print()

audio_queue = queue.Queue(maxsize=8)
start_event = threading.Event()
player = threading.Thread(target=play_worker, args=(audio_queue, start_event), daemon=True)
player.start()

print(f"Buffering first {PREFILL_CHUNKS} chunks...")

all_chunks = []

chunk_count = 0
for result in model.generate_custom_voice(
    text=text,
    speaker="ono_anna",
    language="Japanese",
    instruct="落ち着いた声で、はっきりとした発音。",
    stream=True,
    streaming_interval=2.0,
):
    chunk_count += 1
    audio = np.array(result.audio, dtype=np.float32)
    duration = len(audio) / SAMPLE_RATE
    print(f"  Chunk {chunk_count}: {duration:.2f}s ({'streaming' if result.is_streaming_chunk else 'final'})")
    audio_queue.put(audio)
    all_chunks.append(audio)

    if chunk_count == PREFILL_CHUNKS:
        print("Starting playback...")
        start_event.set()

# In case total chunks < PREFILL_CHUNKS, start playback anyway
start_event.set()

# Signal end and wait for playback to finish
audio_queue.put(None)
player.join()

# Save all chunks concatenated as a single wav file
combined = np.concatenate(all_chunks)
output_path = "streaming_combined.wav"
sf.write(output_path, combined, SAMPLE_RATE)
total_duration = len(combined) / SAMPLE_RATE
print(f"\nDone! {chunk_count} chunks played.")
print(f"Saved combined audio to {output_path} ({total_duration:.2f}s)")
