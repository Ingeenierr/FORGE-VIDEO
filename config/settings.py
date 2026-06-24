"""
Configuration settings for the Voice E-commerce Agent.
Centralizes all API keys, model names, and paths.
"""

# === EAR CONFIG (Whisper) ===
WHISPER_MODEL = "tiny"  # Options: tiny, base, small, medium, large
WHISPER_DEVICE = "cpu"  # Use 'cuda' if GPU available

# === BRAIN CONFIG (Groq) ===
GROQ_API_KEY = ""  # Set your Groq API key here or via env var GROQ_API_KEY
GROQ_MODEL = "llama-3.1-70b-versatile"  # Free tier model
GROQ_MAX_TOKENS = 300
GROQ_TEMPERATURE = 0.7

# === VOICE CONFIG (gTTS) ===
GTTS_LANG = "en"  # Default language for TTS
GTTS_SLOW = False  # Speech speed

# === PATHS ===
AUDIO_INPUT_DIR = "audio"
OUTPUT_DIR = "outputs"
DATA_DIR = "data"
INVENTORY_FILE = "data/inventory.csv"

# === AGENT CONFIG ===
SYSTEM_PROMPT = """You are a helpful e-commerce shopping assistant. 
You help customers find products, check availability, and answer questions about an online store.
Be concise, friendly, and professional. Keep responses under 2 sentences when possible.
If you don't know something, admit it honestly rather than making up information."""
