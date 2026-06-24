"""
VOICE Module: Text-to-Speech using gTTS (Google Text-to-Speech)
Converts AI responses into natural-sounding speech.
"""

import os
from gtts import gTTS
from config.settings import GTTS_LANG, GTTS_SLOW, OUTPUT_DIR


class Voice:
    """Handles text-to-speech conversion using Google's gTTS."""
    
    def __init__(self, lang: str = GTTS_LANG, slow: bool = GTTS_SLOW):
        """
        Initialize gTTS engine.
        
        Args:
            lang: Default language code for speech
            slow: Whether to speak slowly
        """
        self.lang = lang
        self.slow = slow
        print(f"🗣️  Voice module initialized (lang={lang}, slow={slow})")
    
    def speak(self, text: str, output_filename: str = "response.mp3", 
              lang: str = None) -> str:
        """
        Convert text to speech and save as MP3 file.
        
        Args:
            text: Text to convert to speech
            output_filename: Name of the output file
            lang: Language override (uses default if None)
            
        Returns:
            Full path to the generated audio file
        """
        # Ensure output directory exists
        os.makedirs(OUTPUT_DIR, exist_ok=True)
        
        output_path = os.path.join(OUTPUT_DIR, output_filename)
        language = lang or self.lang
        
        print(f"🔊 Generating speech: '{text[:50]}...'")
        print(f"📁 Saving to: {output_path}")
        
        try:
            tts = gTTS(text=text, lang=language, slow=self.slow)
            tts.save(output_path)
            print(f"✅ Speech generated successfully: {output_path}")
            return output_path
            
        except Exception as e:
            print(f"❌ Error generating speech: {e}")
            raise
    
    def speak_and_play(self, text: str, output_filename: str = "response.mp3",
                       lang: str = None, autoplay: bool = False) -> str:
        """
        Generate speech and optionally play it immediately.
        
        Args:
            text: Text to convert to speech
            output_filename: Name of the output file
            lang: Language override
            autoplay: Whether to play the audio after generation
            
        Returns:
            Full path to the generated audio file
        """
        output_path = self.speak(text, output_filename, lang)
        
        if autoplay:
            self._play_audio(output_path)
        
        return output_path
    
    def _play_audio(self, audio_path: str):
        """Play an audio file using system default player."""
        import platform
        import subprocess
        
        system = platform.system()
        
        try:
            if system == "Windows":
                os.startfile(audio_path)
            elif system == "Darwin":  # macOS
                subprocess.call(["afplay", audio_path])
            else:  # Linux
                subprocess.call(["aplay", audio_path])
                
            print("🔊 Audio playback started.")
        except Exception as e:
            print(f"⚠️  Could not play audio automatically: {e}")
            print(f"   Manual playback: {audio_path}")
    
    def detect_language_from_code(self, text: str) -> str:
        """
        Simple heuristic to detect language from text.
        This is a fallback - Whisper provides better language detection.
        
        Args:
            text: Text to analyze
            
        Returns:
            ISO language code
        """
        # Common words in different languages
        indicators = {
            'es': ['el', 'la', 'los', 'las', 'de', 'que', 'y', 'en'],
            'fr': ['le', 'la', 'les', 'de', 'et', 'est', 'en', 'une'],
            'de': ['der', 'die', 'das', 'und', 'ist', 'ein', 'eine'],
            'it': ['il', 'la', 'i', 'le', 'di', 'che', 'e', 'una'],
            'pt': ['o', 'a', 'os', 'as', 'de', 'que', 'e', 'um'],
        }
        
        text_lower = text.lower().split()
        
        scores = {lang: 0 for lang in indicators}
        for word in text_lower:
            for lang, words in indicators.items():
                if word in words:
                    scores[lang] += 1
        
        # Return language with highest score, or default to English
        best_lang = max(scores, key=scores.get)
        if scores[best_lang] > 0:
            return best_lang
        
        return 'en'


# Quick test
if __name__ == "__main__":
    voice = Voice()
    test_text = "Hello! Welcome to our store. How can I help you today?"
    output_file = voice.speak(test_text, "test_response.mp3")
    print(f"\nGenerated: {output_file}")
