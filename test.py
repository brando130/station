import io
import base64
import requests
import sounddevice as sd
import soundfile as sf
from pathlib import Path

SERVER_URL = "http://localhost:8765"
LLM_URL = "http://127.0.0.1:5005"
FORGE_URL = "http://127.0.0.1:7861"

def llm(prompt, temperature=0.7):
    response = requests.post(f"{LLM_URL}/v1/chat/completions", json={
        "messages": [{"role": "user", "content": prompt}],
        "temperature": temperature,
        "chat_template_kwargs": {"enable_thinking": False}
    })
    response.raise_for_status()
    return response.json()["choices"][0]["message"]["content"]

def tts(text, voice="af_heart", speed=1.0):
    response = requests.post(f"{SERVER_URL}/tts", data={
        "text": text,
        "voice": voice,
        "speed": speed
    })
    response.raise_for_status()
    audio, sample_rate = sf.read(io.BytesIO(response.content))
    sd.play(audio, sample_rate)
    sd.wait()

def zit(
    prompt,
    negative_prompt="",
    sampler_name="LCM",
    scheduler="normal",
    steps=20,
    cfg_scale=1.0,
    width=800,
    height=600,
    seed=-1,
    output="output.png",
):
    payload = {
        "prompt": prompt,
        "negative_prompt": negative_prompt,
        "sampler_name": sampler_name,
        "scheduler": scheduler,
        "steps": steps,
        "cfg_scale": cfg_scale,
        "width": width,
        "height": height,
        "seed": seed,
    }
    response = requests.post(f"{FORGE_URL}/sdapi/v1/txt2img", json=payload)
    response.raise_for_status()
    image_data = response.json()["images"][0]
    image_bytes = base64.b64decode(image_data)
    Path(output).write_bytes(image_bytes)
    print(f"Saved to {output}")

if __name__ == "__main__":
    response = llm("Say something brief and poetic about Las Vegas at night.")
    print(response)
    tts(response)
    zit(f"{response}, las vegas at night, cinematic")