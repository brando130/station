import os
import re
import json
import time
import queue
import threading
import httpx
import base64
from contextlib import asynccontextmanager
from fastapi import BackgroundTasks, FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import Response, StreamingResponse
from pydantic import BaseModel
from dotenv import load_dotenv
from google import genai
from google.genai import types
from selenium import webdriver
from selenium.webdriver.chrome.options import Options
from selenium.webdriver.chrome.service import Service
from selenium.webdriver.common.by import By
from selenium.webdriver.support.ui import WebDriverWait
from selenium.webdriver.support import expected_conditions as EC
from webdriver_manager.chrome import ChromeDriverManager
import sounddevice as sd
from vosk import Model, KaldiRecognizer

load_dotenv()

# ── Service URLs ───────────────────────────────────────────────────────────
LLM_URL      = os.getenv("LLM_URL",      "http://127.0.0.1:5005")
LLM_MGMT_URL = os.getenv("LLM_MGMT_URL", "http://127.0.0.1:5000")
TTS_URL      = os.getenv("TTS_URL",      "http://localhost:8765")
FORGE_URL    = os.getenv("FORGE_URL",    "http://127.0.0.1:7861")
VOSK_MODEL   = os.getenv("VOSK_MODEL",   "vosk-model-en-us-0.22-lgraph")
WAKE_WORD    = os.getenv("WAKE_WORD",    "assistant").lower()
SAMPLE_RATE  = 16000

# ── Gemini Client ──────────────────────────────────────────────────────────
gemini = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))

# ── Chrome singleton ───────────────────────────────────────────────────────
_chrome = None

def start_chrome():
    global _chrome
    print("[INFO] Starting Chrome for image search...")
    options = Options()
    # Park off-screen — headless mode causes Google to serve degraded pages
    options.add_argument("--window-position=-32000,-32000")
    options.add_argument("--window-size=1400,1050")
    options.add_argument("--no-sandbox")
    options.add_argument("--disable-dev-shm-usage")
    options.add_argument("--disable-blink-features=AutomationControlled")
    options.add_experimental_option("excludeSwitches", ["enable-automation"])
    options.add_experimental_option("useAutomationExtension", False)

    service = Service(ChromeDriverManager().install())
    _chrome = webdriver.Chrome(service=service, options=options)
    _chrome.execute_cdp_cmd("Page.addScriptToEvaluateOnNewDocument", {
        "source": "Object.defineProperty(navigator, 'webdriver', {get: () => undefined})"
    })
    _chrome.get("https://www.google.com")
    time.sleep(2)
    try:
        WebDriverWait(_chrome, 4).until(
            EC.element_to_be_clickable((By.XPATH, '//button[contains(@id,"W0wltc") or contains(@aria-label,"Accept")]'))
        ).click()
        time.sleep(1)
    except Exception:
        pass
    print("[INFO] Chrome ready")

def stop_chrome():
    global _chrome
    if _chrome:
        _chrome.quit()
        _chrome = None
        print("[INFO] Chrome closed")

def scrape_images(query: str, n: int = 5) -> list[str]:
    """Scrape Google Images using geometry-based selection. No class names."""
    if not _chrome:
        raise RuntimeError("Chrome not initialized")
    url = "https://www.google.com/search?q=%s&tbm=isch&biw=1400&bih=1050" % query.replace(" ", "+")
    _chrome.get(url)
    time.sleep(3)

    results = []
    seen = set()
    imgs = _chrome.find_elements(By.TAG_NAME, "img")
    for img in imgs:
        if len(results) >= n:
            break
        try:
            src = img.get_attribute("src") or ""
            w   = int(img.get_attribute("width")  or 0)
            h   = int(img.get_attribute("height") or 0)
            if w > 100 and h > 100 and src.startswith("data:image/jpeg;base64") and src not in seen:
                results.append(src)
                seen.add(src)
        except Exception:
            pass
    return results

# ── Vosk Wake Word Listener ────────────────────────────────────────────────
_vosk_model = None
_ws_clients: list[WebSocket] = []

def get_vosk_model():
    global _vosk_model
    if _vosk_model is None:
        print(f"[INFO] Loading Vosk model from '{VOSK_MODEL}'...")
        _vosk_model = Model(VOSK_MODEL)
        print("[INFO] Vosk model loaded")
    return _vosk_model

_voice_active = True  # starts enabled
_last_transcript = ""
_last_transcript_time = 0.0

def vosk_listener():
    """Background thread — listens continuously, pushes transcripts to WS clients."""
    model = get_vosk_model()
    recognizer = KaldiRecognizer(model, SAMPLE_RATE)
    audio_q = queue.Queue()

    def audio_callback(indata, frames, time, status):
        audio_q.put(bytes(indata))

    print("[INFO] Wake word listener started — say 'ASSISTANT'")
    with sd.RawInputStream(samplerate=SAMPLE_RATE, blocksize=8000,
                           dtype="int16", channels=1, callback=audio_callback):
        while True:
            data = audio_q.get()
            if not _voice_active:
                continue
            if recognizer.AcceptWaveform(data):
                result = json.loads(recognizer.Result())
                text = result.get("text", "").strip()
                if text and WAKE_WORD in text.lower():
                    global _last_transcript, _last_transcript_time
                    now = time.time()
                    if text == _last_transcript and now - _last_transcript_time < 3.0:
                        continue  # duplicate within 3 seconds, skip
                    _last_transcript = text
                    _last_transcript_time = now
                    print(f"[INFO] Wake word detected: '{text}'")
                    for ws in list(_ws_clients):
                        try:
                            import asyncio
                            asyncio.run_coroutine_threadsafe(
                                ws.send_json({"type": "transcript", "text": text}),
                                _event_loop
                            )
                        except Exception:
                            pass

# ── App lifespan ───────────────────────────────────────────────────────────
_event_loop = None

@asynccontextmanager
async def lifespan(app: FastAPI):
    global _event_loop
    import asyncio
    _event_loop = asyncio.get_event_loop()
    start_chrome()
    # Start Vosk listener in background thread
    t = threading.Thread(target=vosk_listener, daemon=True)
    t.start()
    yield
    stop_chrome()

# ── App ────────────────────────────────────────────────────────────────────
app = FastAPI(title="Local AI Assistant", version="0.1.0", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173", "*"],
    allow_methods=["*"],
    allow_headers=["*"],
    allow_credentials=True,
)

# ── Request Models ─────────────────────────────────────────────────────────
class ChatRequest(BaseModel):
    message: str
    system_prompt: str = "You are a helpful assistant."
    temperature: float = 0.7
    history: list[dict] = []
    image: str | None = None   # base64 jpeg from webcam, no data URI prefix
    voice: str | None = None   # TTS voice for /chat/stream (e.g. "af_heart")

class TTSRequest(BaseModel):
    text: str
    voice: str  = "af_heart"
    speed: float = 1.0

class DiffuseRequest(BaseModel):
    prompt: str
    negative_prompt: str  = ""
    sampler_name: str     = "LCM"
    scheduler: str        = "normal"
    steps: int            = 20
    cfg_scale: float      = 1.0
    width: int            = 800
    height: int           = 600
    seed: int             = -1

class SearchRequest(BaseModel):
    query: str

class ImageSearchRequest(BaseModel):
    query: str
    n: int = 5

class LoadModelRequest(BaseModel):
    model_name: str
    args: dict = {}
    settings: dict = {}

# ── /health ────────────────────────────────────────────────────────────────
@app.get("/health")
async def health():
    results = {}
    async with httpx.AsyncClient(timeout=2.0) as client:
        for name, url in [("llm", LLM_URL), ("tts", TTS_URL), ("forge", FORGE_URL)]:
            try:
                await client.get(url)
                results[name] = "ok"
            except Exception:
                results[name] = "unreachable"
    results["api"] = "ok"
    return results

# ── /api/skins ─────────────────────────────────────────────────────────────
@app.get("/api/skins")
async def list_skins():
    import glob, json as _json
    from pathlib import Path
    skins_dir = Path(__file__).parent / "ui" / "public" / "skins"
    skin_files = sorted(skins_dir.glob("*.json"))
    ids = []
    for f in skin_files:
        try:
            skin = _json.loads(f.read_text(encoding="utf-8"))
            if "id" in skin:
                ids.append(skin["id"])
        except Exception:
            pass
    return ids

# ── /voice/enable & /voice/disable ────────────────────────────────────────
@app.post("/voice/enable")
async def voice_enable():
    global _voice_active
    _voice_active = True
    print("[INFO] Voice listener enabled")
    return {"status": "enabled"}

@app.post("/voice/disable")
async def voice_disable():
    global _voice_active
    _voice_active = False
    print("[INFO] Voice listener disabled")
    return {"status": "disabled"}

# ── /ws/voice ──────────────────────────────────────────────────────────────
@app.websocket("/ws/voice")
async def voice_ws(websocket: WebSocket):
    await websocket.accept()
    _ws_clients.append(websocket)
    print(f"[INFO] Voice WebSocket client connected ({len(_ws_clients)} total)")
    try:
        while True:
            await websocket.receive_text()  # keep alive
    except WebSocketDisconnect:
        _ws_clients.remove(websocket)
        print(f"[INFO] Voice WebSocket client disconnected ({len(_ws_clients)} total)")

# ── /chat ──────────────────────────────────────────────────────────────────
@app.post("/chat")
async def chat(req: ChatRequest):
    messages = [{"role": "system", "content": req.system_prompt}]
    messages += req.history

    # Build user message — plain text or vision (text + image)
    if req.image:
        user_content = [
            {"type": "text", "text": req.message},
            {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{req.image}"}},
        ]
    else:
        user_content = req.message

    messages.append({"role": "user", "content": user_content})

    payload = {
        "messages": messages,
        "temperature": req.temperature,
        "chat_template_kwargs": {"enable_thinking": False},
    }

    async with httpx.AsyncClient(timeout=60.0) as client:
        try:
            r = await client.post(f"{LLM_URL}/v1/chat/completions", json=payload)
            if not r.is_success:
                print(f"[ERROR] LLM returned {r.status_code}: {r.text[:500]}")
            r.raise_for_status()
        except httpx.HTTPError as e:
            raise HTTPException(status_code=502, detail=f"LLM error: {e}")

    content = r.json()["choices"][0]["message"]["content"]
    return {"response": content}

# ── /tts ───────────────────────────────────────────────────────────────────

# ── /chat/stream ───────────────────────────────────────────────────────────
#
# SSE endpoint. Streams two event types to the client:
#   event: text   — full LLM response accumulated so far (for display)
#   event: audio  — base64-encoded raw PCM int16 chunk from Kokoro (for playback)
#   event: done   — signals end of response
#
# Flow: LLM token stream → sentence accumulator → Kokoro /tts/stream → PCM chunks
#
@app.post("/chat/stream")
async def chat_stream(req: ChatRequest):
    messages = [{"role": "system", "content": req.system_prompt}]
    messages += req.history

    if req.image:
        user_content = [
            {"type": "text",      "text": req.message},
            {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{req.image}"}},
        ]
    else:
        user_content = req.message

    messages.append({"role": "user", "content": user_content})

    payload = {
        "messages":    messages,
        "temperature": req.temperature,
        "stream":      True,
        "chat_template_kwargs": {"enable_thinking": False},
    }

    # voice passed by frontend (we add it to ChatRequest below)
    tts_voice = getattr(req, "voice", "af_heart") or "af_heart"

    async def event_stream():
        sentence_buf = ""
        full_text    = ""

        async with httpx.AsyncClient(timeout=120.0) as llm_client:
            try:
                async with llm_client.stream(
                    "POST",
                    f"{LLM_URL}/v1/chat/completions",
                    json=payload,
                ) as resp:
                    resp.raise_for_status()
                    async for line in resp.aiter_lines():
                        if not line.startswith("data:"):
                            continue
                        data = line[5:].strip()
                        if data == "[DONE]":
                            break
                        try:
                            chunk = json.loads(data)
                            token = chunk["choices"][0]["delta"].get("content", "")
                        except Exception:
                            continue
                        if not token:
                            continue

                        full_text    += token
                        sentence_buf += token

                        # Emit text event so the frontend can display tokens live
                        yield f"event: text\ndata: {json.dumps({'text': full_text})}\n\n"

                        # Flush to Kokoro when we hit a sentence boundary
                        # but NOT if a {{...}} tag is still open (arriving token by token)
                        if re.search(r'[.!?]["\'\']?\s*$', sentence_buf.rstrip()):
                            open_tags = sentence_buf.count('{{') - sentence_buf.count('}}')
                            if open_tags <= 0:
                                sentence = sentence_buf.strip()
                                sentence_buf = ""
                                async for audio_event in _kokoro_sentence(sentence, tts_voice):
                                    yield audio_event

            except Exception as e:
                yield f"event: error\ndata: {json.dumps({'error': str(e)})}\n\n"
                return

        # Flush any trailing partial sentence (no terminal punctuation)
        if sentence_buf.strip():
            async for audio_event in _kokoro_sentence(sentence_buf.strip(), tts_voice):
                yield audio_event

        yield "event: done\ndata: {}\n\n"

    return StreamingResponse(event_stream(), media_type="text/event-stream")


async def _kokoro_sentence(sentence: str, voice: str):
    """Yield SSE audio events for one sentence streamed from Kokoro /tts/stream."""
    # Strip all {{...}} tool/emotion tags before speaking
    clean = re.sub(r'\{\{[^}]+\}\}', '', sentence).strip()
    if not clean:
        return
    try:
        async with httpx.AsyncClient(timeout=30.0) as tts_client:
            async with tts_client.stream(
                "POST",
                f"{TTS_URL}/tts/stream",
                data={"text": clean, "voice": voice, "speed": 1.0},
            ) as tts_resp:
                if not tts_resp.is_success:
                    print(f"[WARN] Kokoro /tts/stream returned {tts_resp.status_code}")
                    return
                async for chunk in tts_resp.aiter_bytes(chunk_size=4096):
                    if chunk:
                        encoded = base64.b64encode(chunk).decode()
                        yield f"event: audio\ndata: {json.dumps({'pcm': encoded})}\n\n"
    except Exception as e:
        print(f"[WARN] Kokoro stream error: {e}")


@app.post("/tts")
async def tts(req: TTSRequest):
    async with httpx.AsyncClient(timeout=30.0) as client:
        try:
            r = await client.post(f"{TTS_URL}/tts", data={
                "text":  req.text,
                "voice": req.voice,
                "speed": req.speed,
            })
            r.raise_for_status()
        except httpx.HTTPError as e:
            raise HTTPException(status_code=502, detail=f"TTS error: {e}")

    return Response(content=r.content, media_type="audio/wav")

# ── /search ────────────────────────────────────────────────────────────────
@app.post("/search")
async def search(req: SearchRequest):
    contents = [
        types.Content(
            role="user",
            parts=[types.Part.from_text(text=req.query)],
        )
    ]
    tools = [types.Tool(googleSearch=types.GoogleSearch())]
    config = types.GenerateContentConfig(
        tools=tools,
    )

    try:
        response = gemini.models.generate_content(
            model="gemini-flash-lite-latest",
            contents=contents,
            config=config,
        )
    except Exception as e:
        raise HTTPException(status_code=502, detail=f"Gemini error: {e}")

    return {"response": response.text}

# ── /image-search ──────────────────────────────────────────────────────────
@app.post("/image-search")
async def image_search(req: ImageSearchRequest):
    try:
        images = scrape_images(req.query, req.n)
    except Exception as e:
        raise HTTPException(status_code=502, detail=f"Image search error: {e}")
    if not images:
        raise HTTPException(status_code=404, detail="No images found")
    # Each item is a full data URI — ready for <img src="..."> directly
    return {"images": images}

# ── /model/list ────────────────────────────────────────────────────────────
@app.get("/model/list")
async def model_list():
    async with httpx.AsyncClient(timeout=10.0) as client:
        try:
            r = await client.get(f"{LLM_MGMT_URL}/v1/internal/model/list")
            r.raise_for_status()
        except httpx.HTTPError as e:
            raise HTTPException(status_code=502, detail=f"Model list error: {e}")
    return r.json()

# ── /model/info ─────────────────────────────────────────────────────────────
@app.get("/model/info")
async def model_info():
    async with httpx.AsyncClient(timeout=10.0) as client:
        try:
            r = await client.get(f"{LLM_MGMT_URL}/v1/internal/model/info")
            r.raise_for_status()
        except httpx.HTTPError as e:
            raise HTTPException(status_code=502, detail=f"Model info error: {e}")
    return r.json()

# ── /model/unload ───────────────────────────────────────────────────────────
@app.post("/model/unload")
async def model_unload():
    async with httpx.AsyncClient(timeout=30.0) as client:
        try:
            r = await client.post(f"{LLM_MGMT_URL}/v1/internal/model/unload")
            r.raise_for_status()
        except httpx.HTTPError as e:
            raise HTTPException(status_code=502, detail=f"Model unload error: {e}")
    print("[INFO] LLM unloaded from VRAM")
    return {"status": "unloaded"}

# ── /model/load ─────────────────────────────────────────────────────────────
@app.post("/model/load")
async def model_load(req: LoadModelRequest):
    payload = {"model_name": req.model_name, "args": req.args, "settings": req.settings}
    async with httpx.AsyncClient(timeout=120.0) as client:
        try:
            r = await client.post(f"{LLM_MGMT_URL}/v1/internal/model/load", json=payload)
            r.raise_for_status()
        except httpx.HTTPError as e:
            raise HTTPException(status_code=502, detail=f"Model load error: {e}")
    print(f"[INFO] LLM loaded: {req.model_name}")
    return {"status": "loaded", "model": req.model_name}

# ── /diffuse ───────────────────────────────────────────────────────────────
@app.post("/diffuse")
async def diffuse(req: DiffuseRequest, background_tasks: BackgroundTasks):
    payload = {
        "prompt":          req.prompt,
        "negative_prompt": req.negative_prompt,
        "sampler_name":    req.sampler_name,
        "scheduler":       req.scheduler,
        "steps":           req.steps,
        "cfg_scale":       req.cfg_scale,
        "width":           req.width,
        "height":          req.height,
        "seed":            req.seed,
    }

    # Get currently loaded model name before unloading
    current_model = None
    async with httpx.AsyncClient(timeout=10.0) as client:
        try:
            r = await client.get(f"{LLM_MGMT_URL}/v1/internal/model/info")
            current_model = r.json().get("model_name")
        except Exception:
            pass

    # Unload LLM to free VRAM
    if current_model:
        async with httpx.AsyncClient(timeout=30.0) as client:
            try:
                await client.post(f"{LLM_MGMT_URL}/v1/internal/model/unload")
                print(f"[INFO] Unloaded LLM ({current_model}) before diffusion")
            except Exception as e:
                print(f"[WARN] Could not unload LLM: {e}")

    # Run diffusion with full VRAM
    async with httpx.AsyncClient(timeout=300.0) as client:
        try:
            r = await client.post(f"{FORGE_URL}/sdapi/v1/txt2img", json=payload)
            r.raise_for_status()
        except httpx.HTTPError as e:
            # Always attempt LLM reload before raising
            if current_model:
                async with httpx.AsyncClient(timeout=120.0) as rc:
                    try:
                        await rc.post(f"{LLM_MGMT_URL}/v1/internal/model/load", json={"model_name": current_model})
                    except Exception:
                        pass
            raise HTTPException(status_code=502, detail=f"Forge error: {e}")

    image_b64 = r.json()["images"][0]

    # Reload LLM in the background — return the image immediately
    # Frontend should disable Send until it receives a /model/info ping confirming reload
    async def reload_llm():
        async with httpx.AsyncClient(timeout=120.0) as client:
            try:
                await client.post(f"{LLM_MGMT_URL}/v1/internal/model/load", json={"model_name": current_model})
                print(f"[INFO] Reloaded LLM ({current_model}) after diffusion")
            except Exception as e:
                print(f"[WARN] Could not reload LLM: {e}")

    if current_model:
        background_tasks.add_task(reload_llm)

    return {"image": image_b64, "reloading": bool(current_model)}