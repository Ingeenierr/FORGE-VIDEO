"""
AGENT Module: Orchestrates the Ear-Brain-Voice Pipeline
Main entry point for processing voice input and generating spoken responses.
"""

import os
from datetime import datetime
from src.ear import Ear
from src.brain import Brain
from src.voice import Voice
from config.settings import AUDIO_INPUT_DIR, OUTPUT_DIR


class VoiceAgent:
    """
    Main agent that coordinates speech-to-text, LLM reasoning, and text-to-speech.
    
    Usage:
        agent = VoiceAgent()
        response = agent.process("audio/my_question.wav")
        print(f"Response saved to: {response}")
    """
    
    def __init__(self):
        """Initialize all three modules (Ear, Brain, Voice)."""
        print("\n" + "="*60)
        print("🤖 Initializing Voice E-commerce Agent")
        print("="*60)
        
        self.ear = Ear()
        self.brain = Brain()
        self.voice = Voice()
        
        print("✅ All modules initialized successfully!\n")
    
    def process(self, audio_path: str, play_response: bool = False) -> dict:
        """
        Process an audio file through the complete pipeline.
        
        Args:
            audio_path: Path to input audio file
            play_response: Whether to auto-play the generated response
            
        Returns:
            dict with keys: 'input_text', 'language', 'response_text', 
                           'audio_output', 'timestamp'
        """
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        
        print("\n" + "="*60)
        print(f"🎯 Processing: {audio_path}")
        print("="*60)
        
        # Step 1: EAR - Transcribe speech to text
        print("\n[STEP 1/3] 👂 Listening...")
        transcription = self.ear.transcribe(audio_path)
        user_text = transcription['text']
        detected_lang = transcription['language']
        
        if not user_text.strip():
            return {
                'error': 'No speech detected in audio',
                'timestamp': timestamp
            }
        
        # Step 2: BRAIN - Generate contextual response
        print("\n[STEP 2/3] 🧠 Thinking...")
        response_text = self.brain.ask(user_text, detected_lang)
        
        # Step 3: VOICE - Convert response to speech
        print("\n[STEP 3/3] 🗣️  Speaking...")
        # Map language codes to gTTS supported codes
        gtts_lang_map = {
            'en': 'en', 'ur': 'ur', 'hi': 'hi', 'es': 'es', 'fr': 'fr',
            'de': 'de', 'it': 'it', 'pt': 'pt', 'ru': 'ru', 'ja': 'ja',
            'ko': 'ko', 'zh': 'zh-CN', 'ar': 'ar', 'bn': 'bn'
        }
        gtts_lang = gtts_lang_map.get(detected_lang[:2], 'en')
        
        output_filename = f"response_{timestamp}.mp3"
        audio_output = self.voice.speak(
            text=response_text,
            output_filename=output_filename,
            lang=gtts_lang
        )
        
        if play_response:
            self.voice._play_audio(audio_output)
        
        # Compile results
        result = {
            'input_text': user_text,
            'language': detected_lang,
            'response_text': response_text,
            'audio_output': audio_output,
            'timestamp': timestamp
        }
        
        print("\n" + "="*60)
        print("✅ Pipeline Complete!")
        print("="*60)
        print(f"📝 You said: \"{user_text}\"")
        print(f"🌐 Language: {detected_lang}")
        print(f"💬 Response: \"{response_text}\"")
        print(f"🔊 Audio: {audio_output}")
        print("="*60 + "\n")
        
        return result
    
    def process_text(self, text: str, language: str = "en", 
                     play_response: bool = False) -> dict:
        """
        Process text directly (skip speech-to-text).
        Useful for testing the Brain-Voice pipeline.
        
        Args:
            text: Input text query
            language: Language code
            play_response: Whether to auto-play the response
            
        Returns:
            dict with response details
        """
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        
        print("\n" + "="*60)
        print(f"🎯 Processing text input: \"{text}\"")
        print("="*60)
        
        # Step 1: BRAIN - Generate contextual response
        print("\n[STEP 1/2] 🧠 Thinking...")
        response_text = self.brain.ask(text, language)
        
        # Step 2: VOICE - Convert response to speech
        print("\n[STEP 2/2] 🗣️  Speaking...")
        output_filename = f"response_{timestamp}.mp3"
        audio_output = self.voice.speak(
            text=response_text,
            output_filename=output_filename,
            lang=language
        )
        
        if play_response:
            self.voice._play_audio(audio_output)
        
        result = {
            'input_text': text,
            'language': language,
            'response_text': response_text,
            'audio_output': audio_output,
            'timestamp': timestamp
        }
        
        print("\n" + "="*60)
        print("✅ Complete!")
        print(f"💬 Response: \"{response_text}\"")
        print(f"🔊 Audio: {audio_output}")
        print("="*60 + "\n")
        
        return result


# CLI Entry Point
if __name__ == "__main__":
    import sys
    
    print("🚀 Voice E-commerce Agent - Interactive Mode")
    print("Type 'quit' or 'exit' to stop.\n")
    
    agent = VoiceAgent()
    
    # Check if audio file provided as argument
    if len(sys.argv) > 1:
        audio_file = sys.argv[1]
        if os.path.exists(audio_file):
            agent.process(audio_file, play_response=False)
        else:
            print(f"❌ File not found: {audio_file}")
    else:
        # Interactive text mode for testing
        print("📝 No audio file provided. Running in TEXT MODE for testing.")
        print("Enter your questions below:\n")
        
        while True:
            try:
                user_input = input("You: ").strip()
                
                if user_input.lower() in ['quit', 'exit', 'q']:
                    print("👋 Goodbye!")
                    break
                
                if not user_input:
                    continue
                
                agent.process_text(user_input, play_response=False)
                
            except KeyboardInterrupt:
                print("\n👋 Goodbye!")
                break
            except Exception as e:
                print(f"❌ Error: {e}")
