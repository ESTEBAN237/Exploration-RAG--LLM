"""
Transcription d'un fichier audio avec Whisper de  OpenAI - open source.

Le fichier de test est le discours des voeux 2025 du maire.
Whisper a besoin de ffmpeg installé sur la machine.
Installation : pip install -U openai-whisper
"""

import sys
from pathlib import Path

import whisper

DATA_DIR = Path(__file__).resolve().parent.parent / "data" / "documents"
DEFAULT_AUDIO = DATA_DIR / "communication" / "voeux2025_trifouillis.wav"


def transcribe_audio_with_whisper(audio_file, model_name="base"):
    # "base" est un bon compromis vitesse / qualité. Avec "small" ou "medium"
    # la transcription est nettement meilleure mais beaucoup plus lente sur CPU.
    model = whisper.load_model(model_name)
    result = model.transcribe(str(audio_file), language="fr")
    return result["text"]


if __name__ == "__main__":
    audio_path = sys.argv[1] if len(sys.argv) > 1 else DEFAULT_AUDIO
    print("Transcription :")
    print(transcribe_audio_with_whisper(audio_path))
