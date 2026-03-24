# Station

A fully local, multimodal AI assistant with hot-swappable personality skins.

Text, voice, vision, image generation, and web search — all running on your hardware.

---

## What it does

- **Chat** — text and voice input, TTS output
- **Vision** — live webcam feed sent to the LLM as context
- **Image generation** — Stable Diffusion via Forge, triggered by `{{IMAGE: ...}}`
- **Web search** — Gemini-powered, triggered by `{{WEB: ...}}`
- **Image search** — Google Images scraper, triggered by `{{WEB-IMAGE: ...}}`
- **Personality skins** — swap the entire look, voice, and attitude of the assistant via JSON files
- **File attachments** — JPG/PNG (auto-resized), TXT/MD/CSV sent as context
- **Wake word** — say "ASSISTANT" (configurable) to trigger voice input

---

## Prerequisites

You need these services running before starting Station:

| Service | Default URL | Notes |
|---|---|---|
| text-generation-webui | `http://127.0.0.1:5005` (API) / `http://127.0.0.1:5000` (management) | Enable the OpenAI API extension |
| Kokoro TTS | `http://localhost:8765` | |
| Stable Diffusion Forge | `http://127.0.0.1:7861` | |

---

## Setup

### 1. Clone the repo

```bash
git clone https://github.com/yourname/station
cd station
```

### 2. Python backend

```bash
pip install -r requirements.txt
```

### 3. Frontend

```bash
cd ui
npm install
```

### 4. Vosk model (for voice input)

Download and unzip into the project root:

```
https://alphacephei.com/vosk/models/vosk-model-en-us-0.22-lgraph.zip
```

### 5. Environment

Copy `.env.example` to `.env` and fill in your values:

```bash
cp .env.example .env
```

```
LLM_URL=http://127.0.0.1:5005
LLM_MGMT_URL=http://127.0.0.1:5000
TTS_URL=http://localhost:8765
FORGE_URL=http://127.0.0.1:7861
GEMINI_API_KEY=your_key_here
VOSK_MODEL=vosk-model-en-us-0.22-lgraph
WAKE_WORD=assistant
```

### 6. Run

```bash
station.bat
```

Then open `http://localhost:5173`

---

## File structure

```
station/
├── main.py                          # FastAPI backend
├── station.bat                      # One-click startup
├── requirements.txt
├── .env                             # Your config (not committed)
├── .env.example
│
└── ui/
    ├── src/
    │   └── App.jsx                  # React frontend
    └── public/
        ├── skins/
        │   ├── aria.json            # ARIA personality
        │   └── morrigan.json        # Morrigan personality
        ├── prompts/
        │   └── appendix.md          # System prompt appendix (editable)
        ├── settings/
        │   └── diffusion.json       # Stable Diffusion parameters
        └── avatars/
            └── aria/
                ├── idle.mp4
                ├── happy.mp4
                ├── angry.mp4
                ├── sad.mp4
                ├── surprised.mp4
                ├── thinking.mp4
                └── background.mp4  # Optional media canvas background
```

---

## Adding a skin

1. Create `ui/public/skins/yourname.json` — copy `aria.json` as a template
2. Add your personality's `name`, `emoji`, `colors`, `fonts`, `llm.systemPrompt`, `tts.voice`
3. Add `"yourname"` to the `SKIN_IDS` array in `App.jsx`
4. Drop avatar videos in `ui/public/avatars/yourname/`

---

## Tool commands

The LLM can trigger tools inline using double-brace syntax:

```
{{IMAGE: <describe your image>}}       — generates via Stable Diffusion
{{WEB: <describe your search>}}        — searches the web (Gemini)
{{WEB-IMAGE: <describe your search>}}  — finds image thumbnails
{{EMOTION: happy|angry|sad|surprised|thinking}}  — triggers avatar emotion
```

These are automatically injected into the system prompt based on which tools are toggled on in the UI.

---

## License

MIT
