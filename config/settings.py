"""
Configuration settings for the Voice E-commerce Agent.
Centralizes all API keys, model names, and paths.
"""

import os

# Set Hugging Face cache to large storage mount
os.environ['HF_HOME'] = "/mnt/oss/huggingface"
os.environ['TRANSFORMERS_CACHE'] = "/mnt/oss/huggingface"

# === EAR CONFIG (Whisper) ===
WHISPER_MODEL = "base"  # Options: tiny, base, small, medium, large (base supports 99+ languages including Urdu)
WHISPER_DEVICE = "cpu"  # Use 'cuda' if GPU available

# === BRAIN CONFIG (Hugging Face - Free Multilingual Models) ===
# Using FREE unlimited open-source models with NO API keys
# Best lightweight multilingual model: google/flan-t5-large
LLM_MODEL_NAME = "google/flan-t5-large"  # Better quality, still free & unlimited
LLM_MAX_LENGTH = 512
LLM_TEMPERATURE = 0.7

# Alternative FREE unlimited models (no API keys, no rate limits):
# - "mistralai/Mistral-7B-Instruct-v0.2" (excellent, ~14GB RAM, GPU recommended)
# - "meta-llama/Llama-2-7b-chat-hf" (good, ~14GB RAM, requires Hugging Face login)
# - "google/gemma-2b-it" (lightweight, good quality)

# === INVENTORY SEARCH CONFIG ===
# Using BEST free multilingual semantic search model
INVENTORY_SEARCH_MODEL = "sentence-transformers/paraphrase-multilingual-mpnet-base-v2"
# This model supports 50+ languages including Urdu and provides superior semantic search
# It's more accurate than MiniLM while still being free and unlimited
INVENTORY_SEARCH_THRESHOLD = 0.45  # Minimum similarity score (0-1) - slightly lower for better recall
TOP_K_RESULTS = 5  # Number of top matching products to return

# === VOICE CONFIG (gTTS) ===
GTTS_LANG = "en"  # Default language for TTS (auto-detected per query)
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
ALWAYS respond in the SAME LANGUAGE as the user's query (Urdu, English, Spanish, French, etc.).
If the user asks in Urdu, respond in Urdu. If they ask in English, respond in English.
If you don't know something, admit it honestly rather than making up information."""
