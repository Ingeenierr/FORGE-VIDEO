"""
EAR Module: Speech-to-Text and Language Detection
Uses OpenAI Whisper (tiny model) for local, CPU-based transcription.
"""

import whisper
import os
from config.settings import WHISPER_MODEL, WHISPER_DEVICE


class Ear:
    """Handles speech-to-text conversion using Whisper."""
    
    def __init__(self, model_name: str = WHISPER_MODEL, device: str = WHISPER_DEVICE):
        """
        Initialize Whisper model.
        
        Args:
            model_name: Whisper model size ('tiny', 'base', 'small', etc.)
            device: Device to run on ('cpu' or 'cuda')
        """
        print(f"👂 Loading Whisper model '{model_name}' on {device}...")
        self.model = whisper.load_model(model_name, device=device)
        self.device = device
        print("✅ Whisper model loaded successfully.")
    
    def transcribe(self, audio_path: str) -> dict:
        """
        Transcribe an audio file to text.
        
        Args:
            audio_path: Path to the audio file (.wav, .mp3 with ffmpeg, etc.)
            
        Returns:
            dict with keys: 'text', 'language', 'segments'
        """
        if not os.path.exists(audio_path):
            raise FileNotFoundError(f"Audio file not found: {audio_path}")
        
        print(f"🎤 Transcribing: {audio_path}")
        
        # Whisper options for better accuracy
        options = {
            "task": "transcribe",  # 'transcribe' or 'translate' (to English)
            "fp16": False if self.device == "cpu" else True,  # fp16 not supported on CPU
        }
        
        result = self.model.transcribe(audio_path, **options)
        
        text = result["text"].strip()
        language = result.get("language", "unknown")
        segments = result.get("segments", [])
        
        print(f"📝 Detected language: {language}")
        print(f"📝 Transcribed text: {text}")
        
        return {
            "text": text,
            "language": language,
            "segments": segments
        }
    
    def detect_language(self, audio_path: str) -> str:
        """
        Detect the language of an audio file without full transcription.
        
        Args:
            audio_path: Path to the audio file
            
        Returns:
            ISO language code (e.g., 'en', 'es', 'fr')
        """
        # For now, we use the full transcription's language detection
        # In future, we could optimize this with a lighter model
        result = self.transcribe(audio_path)
        return result["language"]


# Quick test
if __name__ == "__main__":
    ear = Ear()
    # Test with a sample file if it exists
    test_file = "audio/test.wav"
    if os.path.exists(test_file):
        result = ear.transcribe(test_file)
        print(f"\nTest result: {result['text']}")
    else:
        print(f"\nNo test file found at {test_file}. Add an audio file to test.")
