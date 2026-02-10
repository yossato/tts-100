# tts-100

いろんなTTS を Apple Silicon 上で動かす mlx-audio のテストスクリプト集。

## セットアップ

```bash
python3.13 -m venv .venv
.venv/bin/pip install mlx-audio
```

## スクリプト

| スクリプト | 内容 |
|-----------|------|
| `test_qwen3_tts.py` | VoiceDesign 基本テスト（英語） |
| `test_qwen3_tts_ja.py` | VoiceDesign 日本語テスト |
| `voice_clone.py` | 参照音声からの Voice Cloning |
| `streaming_tts.py` | ギャップレス ストリーミング再生 |
| `benchmark_tts.py` | 生成速度（RTF）ベンチマーク |

## 使い方

```bash
# Voice Design（参照音声不要）
.venv/bin/python test_qwen3_tts.py

# Voice Cloning（参照音声を用意して実行）
.venv/bin/python voice_clone.py

# ストリーミング再生
.venv/bin/python streaming_tts.py

# ベンチマーク
.venv/bin/python benchmark_tts.py
```

## 詳細ドキュメント

[Wiki](https://github.com/yossato/tts-100/wiki/Qwen3-TTS-mlx-audio) にモデル一覧、言語設定、ストリーミングのトラブルシューティングなどをまとめています。
