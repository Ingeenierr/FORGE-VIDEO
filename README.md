# Voice E-commerce Agent

🤖 **Multilingual Voice-to-Voice E-commerce Shopping Assistant**

An AI-powered voice shopping assistant using the "Ear-Brain-Voice" architecture with zero-cost infrastructure.

## Architecture

```
┌─────────────┐     ┌─────────────┐     ┌─────────────┐
│    EAR      │────▶│    BRAIN    │────▶│    VOICE    │
│  (Whisper)  │     │   (Groq)    │     │    (gTTS)   │
│ Speech→Text │     │   LLM Q&A   │     │ Text→Speech │
└─────────────┘     └─────────────┘     └─────────────┘
```

- **Ear**: OpenAI Whisper (tiny model, local CPU) for speech-to-text + language detection
- **Brain**: Groq Cloud (Llama-3-70B, free tier) for contextual e-commerce responses
- **Voice**: gTTS (Google Text-to-Speech) for spoken output

## Project Structure

```
voice-ecommerce-agent/
├── src/
│   ├── ear.py          # Speech-to-text module
│   ├── brain.py        # LLM reasoning module
│   ├── voice.py        # Text-to-speech module
│   └── agent.py        # Main orchestrator
├── config/
│   └── settings.py     # Configuration & API keys
├── data/
│   └── inventory.csv   # Product inventory
├── audio/              # Input audio files
├── outputs/            # Generated audio responses
├── requirements.txt
└── README.md
```

## Quick Start

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Configure API Keys

Edit `config/settings.py` or set environment variables:

```bash
export GROQ_API_KEY="your_groq_api_key_here"
```

Get your free Groq API key at: https://console.groq.com

### 3. Run the Agent

**Interactive text mode (for testing):**
```bash
python src/agent.py
```

**Process an audio file:**
```bash
python src/agent.py audio/my_question.wav
```

**Programmatic usage:**
```python
from src.agent import VoiceAgent

agent = VoiceAgent()
result = agent.process("audio/question.wav")
print(f"Response: {result['response_text']}")
```

## Features

✅ **Phase 1 (MVP)** - Complete
- [x] Speech-to-text with Whisper (local, CPU)
- [x] Language detection (multilingual support)
- [x] Contextual Q&A with inventory awareness
- [x] Text-to-speech output
- [x] Modular architecture

🚧 **Phase 2** - Planned
- [ ] Real-time audio streaming (WebSocket)
- [ ] Live microphone input
- [ ] Bidirectional streaming (full-duplex)

🚧 **Phase 3** - Planned
- [ ] Web interface (browser widget)
- [ ] Shopify integration
- [ ] Deployment options (Docker, cloud)

## Multilingual Support

The agent automatically detects and responds in the user's language:
- English (en)
- Spanish (es)
- French (fr)
- German (de)
- Italian (it)
- Portuguese (pt)

## Configuration

Edit `config/settings.py` to customize:

```python
# Whisper model (tiny/base/small/medium/large)
WHISPER_MODEL = "tiny"

# Groq model and parameters
GROQ_MODEL = "llama-3.1-70b-versatile"
GROQ_MAX_TOKENS = 300

# TTS settings
GTTS_LANG = "en"
GTTS_SLOW = False
```

## Troubleshooting

### MP3 files not working on Windows?
Whisper requires `ffmpeg` for MP3 support. Options:
1. Convert MP3 to WAV: `ffmpeg -i input.mp3 output.wav`
2. Install ffmpeg: `choco install ffmpeg` (Windows) or `brew install ffmpeg` (macOS)

### Groq API errors?
- Verify your API key is set correctly
- Check rate limits on free tier
- Ensure internet connectivity

### No audio output?
- Check that the `outputs/` directory exists
- Verify gTTS has internet access (requires Google's servers)

## License

MIT License - Free for personal and commercial use

## Contributing

This is a zero-cost MVP. Contributions welcome for:
- Performance optimizations
- Additional language support
- Web interface development
- E-commerce platform integrations

---

**Built with ❤️ using open-source and free-tier services**
