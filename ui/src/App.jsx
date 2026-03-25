import { useState, useEffect, useRef, useCallback } from "react";
import ReactMarkdown from "react-markdown";

const API = import.meta.env.VITE_API_URL || "http://localhost:8000";

// ── Skin & Prompt Loading ──────────────────────────────────────────────────
async function loadSkins() {
  const ids = await fetch(`${API}/api/skins`).then(r => r.json());
  const skins = {};
  for (const id of ids) {
    const skin = await fetch(`/skins/${id}.json`).then(r => r.json());
    skins[id] = skin;
  }
  return skins;
}

async function loadAppendix() {
  const r = await fetch(`/prompts/appendix.md`);
  return await r.text();
}

const TOOLS = [
  { key: "MIC",       label: "MIC",       emojiOn: "🔊", emojiOff: "🔉" },
  { key: "WEBCAM",    label: "WEBCAM",    emojiOn: "📡", emojiOff: "👁"  },
  { key: "DIFFUSION", label: "DIFFUSION", emojiOn: "🖼", emojiOff: "🖍" },
  { key: "WEB",       label: "WEB",       emojiOn: "🌍", emojiOff: "🌐" },
  { key: "WEB-IMAGE", label: "WEB-IMAGE", emojiOn: "🌄", emojiOff: "🌑" },
  { key: "TTS",       label: "TTS",       emojiOn: "🗨", emojiOff: "🤐" },
];

// ── Helpers ────────────────────────────────────────────────────────────────
function hex2rgba(hex, alpha) {
  const r = parseInt(hex.slice(1, 3), 16);
  const g = parseInt(hex.slice(3, 5), 16);
  const b = parseInt(hex.slice(5, 7), 16);
  return `rgba(${r},${g},${b},${alpha})`;
}

function buildFontUrl(skin) {
  const d = skin.fonts;
  const df = d.display.replace(/ /g, "+");
  const bf = d.body.replace(/ /g, "+");
  return `https://fonts.googleapis.com/css2?family=${df}:wght@${d.displayWeights}&family=${bf}:ital,wght@${d.bodyWeights}&display=swap`;
}

function nowTs() {
  return new Date().toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" });
}

function stripMarkdown(text) {
  return text
    .replace(/\*\*\*(.*?)\*\*\*/g, "$1")   // bold italic
    .replace(/\*\*(.*?)\*\*/g, "$1")        // bold
    .replace(/\*(.*?)\*/g, "$1")            // italic
    .replace(/~~(.*?)~~/g, "$1")            // strikethrough
    .replace(/`{1,3}[^`]*`{1,3}/g, "")     // inline code / code blocks
    .replace(/^#{1,6}\s+/gm, "")           // headings
    .replace(/^\s*[-*+]\s+/gm, "")         // bullet points
    .replace(/^\s*\d+\.\s+/gm, "")         // numbered lists
    .replace(/\[([^\]]+)\]\([^)]+\)/g, "$1") // links → label only
    .replace(/!\[([^\]]*)\]\([^)]+\)/g, "") // images
    .replace(/>{1,}\s?/gm, "")             // blockquotes
    .replace(/\n{2,}/g, " ")               // collapse multiple newlines
    .trim();
}

// ── TTS Playback ───────────────────────────────────────────────────────────
async function playTTS(text, voice, speed, audioRef) {
  try {
    const clean = stripMarkdown(text);
    const res = await fetch(`${API}/tts`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ text: clean, voice, speed }),
    });
    if (!res.ok) return;
    const blob = await res.blob();
    const url = URL.createObjectURL(blob);
    const audio = new Audio(url);
    if (audioRef) audioRef.current = audio;
    audio.onended = () => {
      URL.revokeObjectURL(url);
      if (audioRef) audioRef.current = null;
    };
    await audio.play();
    return audio;
  } catch (e) {
    console.error("TTS error:", e);
  }
}

// ── Streaming PCM Audio Queue ──────────────────────────────────────────────
// Accepts raw int16 PCM chunks (base64-encoded) and plays them gaplessly
// via Web Audio API. Each chunk is one Kokoro sentence.
function createAudioQueue(onDone) {
  const ctx = new (window.AudioContext || window.webkitAudioContext)({ sampleRate: 24000 });
  let nextStartTime = 0;
  let pending = 0;
  let drained = false;

  function enqueue(base64Chunk) {
    const binary = atob(base64Chunk);
    const bytes = new Uint8Array(binary.length);
    for (let i = 0; i < binary.length; i++) bytes[i] = binary.charCodeAt(i);
    const int16 = new Int16Array(bytes.buffer);
    const float32 = new Float32Array(int16.length);
    for (let i = 0; i < int16.length; i++) float32[i] = int16[i] / 32768.0;

    const buffer = ctx.createBuffer(1, float32.length, 24000);
    buffer.copyToChannel(float32, 0);

    const source = ctx.createBufferSource();
    source.buffer = buffer;
    source.connect(ctx.destination);

    const now = ctx.currentTime;
    const startAt = Math.max(now, nextStartTime);
    source.start(startAt);
    nextStartTime = startAt + buffer.duration;
    pending++;

    source.onended = () => {
      pending--;
      if (drained && pending === 0) {
        ctx.close();
        onDone?.();
      }
    };
  }

  function stop() {
    drained = true;
    ctx.close();
    onDone?.();
  }

  // Call when the SSE stream is done — fires onDone once all audio finishes
  function drain() {
    drained = true;
    if (pending === 0) {
      ctx.close();
      onDone?.();
    }
  }

  return { enqueue, stop, drain };
}

// ── Tool System ────────────────────────────────────────────────────────────

function buildSystemPrompt(skin, tools, appendix) {
  let prompt = skin.llm.systemPrompt;

  if (appendix) {
    const now = new Date().toLocaleString([], {
      weekday: "long", year: "numeric", month: "long",
      day: "numeric", hour: "2-digit", minute: "2-digit"
    });

    const toolDocs = [];
    if (tools.DIFFUSION)    toolDocs.push(`{{IMAGE: <describe your image here>}} — generates an image via Stable Diffusion`);
    if (tools.WEB)          toolDocs.push(`{{WEB: <describe your web search here>}} — searches the web for current information`);
    if (tools["WEB-IMAGE"]) toolDocs.push(`{{WEB-IMAGE: <describe your image search here>}} — finds image thumbnails from the web`);

    let appendixText = appendix.replace("{{CURRENT_TIME}}", now);

    if (toolDocs.length > 0) {
      appendixText = appendixText.replace("{{TOOL_LIST}}", toolDocs.join("\n"));
    } else {
      appendixText = appendixText.replace(/---\s*## Capabilities[\s\S]*$/m, "");
    }

    prompt += "\n\n" + appendixText.trim();
  }

  return prompt;
}

function parseToolCommands(response) {
  const commands = [];
  const pattern = /\{\{(IMAGE|WEB|WEB-IMAGE):\s*([^}]+)\}\}/g;
  let match;
  while ((match = pattern.exec(response)) !== null) {
    commands.push({ type: match[1], query: match[2].trim(), raw: match[0] });
  }

  // Parse emotion tag
  let emotion = null;
  const emotionMatch = response.match(/\{\{EMOTION:\s*([^}]+)\}\}/i);
  if (emotionMatch) emotion = emotionMatch[1].trim().toLowerCase();

  // Strip all tags from display text
  const clean = response
    .replace(/\{\{(IMAGE|WEB|WEB-IMAGE):[^}]+\}\}/g, "")
    .replace(/\{\{EMOTION:[^}]+\}\}/gi, "")
    .replace(/\n{3,}/g, "\n\n")
    .trim();

  return { commands, clean, emotion };
}

async function executeTools(commands, setMediaContent, diffusionSettings = {}, setLlmReloading = null) {
  for (const cmd of commands) {
    try {
      if (cmd.type === "WEB-IMAGE") {
        const res = await fetch(`${API}/image-search`, {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ query: cmd.query, n: 4 }),
        });
        if (!res.ok) continue;
        const data = await res.json();
        if (data.images?.length) {
          setMediaContent({ type: "image-grid", images: data.images, caption: `🌄 ${cmd.query}` });
        }
      } else if (cmd.type === "IMAGE") {
        const res = await fetch(`${API}/diffuse`, {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ prompt: cmd.query, ...diffusionSettings }),
        });
        if (!res.ok) continue;
        const data = await res.json();
        if (data.image) {
          // Show image immediately — don't wait for LLM reload
          setMediaContent({ src: `data:image/png;base64,${data.image}`, caption: `🖼 ${cmd.query}` });
          if (data.reloading && setLlmReloading) {
            setLlmReloading(true);
            // Poll /model/info until LLM is back, then re-enable Send
            const poll = setInterval(async () => {
              try {
                const info = await fetch(`${API}/model/info`).then(r => r.json());
                if (info?.model_name) {
                  clearInterval(poll);
                  setLlmReloading(false);
                }
              } catch (_) {}
            }, 2000);
          }
        }
      } else if (cmd.type === "WEB") {
        const res = await fetch(`${API}/search`, {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ query: cmd.query }),
        });
        if (!res.ok) continue;
        const data = await res.json();
        if (data.response) {
          setMediaContent({ src: null, caption: `🌍 ${cmd.query}`, text: data.response });
        }
      }
    } catch (e) {
      console.error(`Tool execution error (${cmd.type}):`, e);
    }
  }
}


// ── Waveform Bar ───────────────────────────────────────────────────────────
function WaveBar({ active, color, dimColor, index }) {
  const height = active ? `${20 + Math.sin(Date.now() / 200 + index) * 15}%` : "15%";
  return (
    <div style={{
      width: 3, borderRadius: 2,
      background: active ? color : dimColor,
      height,
      transition: "height 0.1s ease",
      opacity: active ? 1 : 0.35,
    }} />
  );
}

// ── Pulse Ring ─────────────────────────────────────────────────────────────
function PulseRing({ color, dimColor, size = 8, active }) {
  return (
    <div style={{ position: "relative", width: size, height: size, display: "flex", alignItems: "center", justifyContent: "center" }}>
      {active && (
        <div style={{
          position: "absolute", inset: -4,
          borderRadius: "50%",
          border: `1px solid ${color}`,
          animation: "pulse-ring 1.4s ease-out infinite",
        }} />
      )}
      <div style={{
        width: size, height: size,
        borderRadius: "50%",
        background: active ? color : dimColor,
        boxShadow: active ? `0 0 8px ${color}` : "none",
        transition: "all 0.3s ease",
      }} />
    </div>
  );
}

// ── Grain Overlay ──────────────────────────────────────────────────────────
function GrainOverlay({ intensity }) {
  if (!intensity) return null;
  return (
    <div style={{
      position: "fixed", inset: 0, pointerEvents: "none", zIndex: 999,
      opacity: intensity,
      backgroundImage: `url("data:image/svg+xml,%3Csvg viewBox='0 0 256 256' xmlns='http://www.w3.org/2000/svg'%3E%3Cfilter id='n'%3E%3CfeTurbulence type='fractalNoise' baseFrequency='0.9' numOctaves='4' stitchTiles='stitch'/%3E%3C/filter%3E%3Crect width='100%25' height='100%25' filter='url(%23n)'/%3E%3C/svg%3E")`,
      backgroundRepeat: "repeat",
      backgroundSize: "128px 128px",
      mixBlendMode: "overlay",
    }} />
  );
}

// ── Status Bar ─────────────────────────────────────────────────────────────
function StatusBar({ state, skin, micFlash }) {
  const { colors, fonts } = skin;
  const [tick, setTick] = useState(0);
  const rafRef = useRef(null);

  useEffect(() => {
    const animate = () => {
      setTick(n => n + 1);
      rafRef.current = requestAnimationFrame(animate);
    };
    rafRef.current = requestAnimationFrame(animate);
    return () => cancelAnimationFrame(rafRef.current);
  }, []);

  const indicators = [
    { label: "MIC",    active: micFlash },
    { label: "LISTEN", active: state === "listening" || micFlash },
    { label: "THINK",  active: state === "thinking"  },
    { label: "SPEAK",  active: state === "responding" },
  ];
  const dimDot  = hex2rgba(colors.accent, 0.2);
  const waveDim = colors.border;

  return (
    <div style={{
      height: 48, flexShrink: 0,
      background: colors.surface,
      borderTop: `1px solid ${colors.border}`,
      display: "flex", alignItems: "center",
      padding: "0 20px", gap: 20,
    }}>
      {indicators.map(ind => (
        <div key={ind.label} style={{ display: "flex", alignItems: "center", gap: 7 }}>
          <PulseRing color={colors.accent} dimColor={dimDot} size={8} active={ind.active} />
          <span style={{
            fontFamily: `'${fonts.body}', monospace`,
            fontSize: 10, letterSpacing: "0.15em",
            color: ind.active ? colors.accent : colors.textDim,
            transition: "color 0.3s",
          }}>{ind.label}</span>
        </div>
      ))}

      <div style={{ marginLeft: "auto" }} />

      <span style={{
        fontFamily: `'${fonts.body}', monospace`,
        fontSize: 10, color: colors.textDim,
        letterSpacing: "0.1em", marginLeft: 16,
      }}>
        {new Date().toLocaleTimeString([], { hour: "2-digit", minute: "2-digit", second: "2-digit" })}
      </span>
    </div>
  );
}

// ── Header Bar ─────────────────────────────────────────────────────────────
function HeaderBar({ skin, onSwitchSkin, allSkins, tools, onToggleTool, neverUse = new Set() }) {
  const { colors, fonts } = skin;
  return (
    <div style={{
      height: 52, flexShrink: 0,
      background: colors.surface,
      borderBottom: `1px solid ${colors.border}`,
      display: "flex", alignItems: "center",
      padding: "0 24px", gap: 16,
    }}>
      <div style={{ display: "flex", alignItems: "baseline", gap: 10 }}>
        <span style={{
          fontFamily: `'${fonts.display}', sans-serif`,
          fontSize: 17, fontWeight: 700,
          color: colors.accent, letterSpacing: "0.2em",
        }}>{skin.name}</span>
        <span style={{
          fontFamily: `'${fonts.body}', monospace`,
          fontSize: 10, color: colors.textDim, letterSpacing: "0.1em",
        }}>{skin.tagline}</span>
      </div>

      <div style={{ marginLeft: "auto", display: "flex", gap: 8, alignItems: "center" }}>
        {TOOLS.map(({ key, label, emojiOn, emojiOff }) => {
          if (neverUse.has(key)) return null;
          const on = tools[key];
          return (
            <button key={key} onClick={() => onToggleTool(key)} style={{
              fontFamily: `'${fonts.body}', monospace`,
              fontSize: 9, letterSpacing: "0.13em",
              color: on ? colors.accent : colors.textDim,
              background: on ? hex2rgba(colors.accent, 0.1) : "transparent",
              border: `1px solid ${on ? hex2rgba(colors.accent, 0.45) : colors.border}`,
              borderRadius: 3, padding: "4px 10px", cursor: "pointer",
              boxShadow: on ? `0 0 8px ${hex2rgba(colors.accent, 0.25)}` : "none",
              transition: "all 0.2s",
              display: "flex", alignItems: "center", gap: 5,
            }}>
              <span>{on ? emojiOn : emojiOff}</span>
              <span>{label}</span>
            </button>
          );
        })}
        <div style={{ width: 1, height: 20, background: colors.border }} />
        <select
          value={skin.id}
          onChange={e => onSwitchSkin(e.target.value)}
          style={{
            fontFamily: `'${fonts.body}', monospace`,
            fontSize: 9, letterSpacing: "0.12em",
            color: colors.accent,
            background: hex2rgba(colors.accent, 0.08),
            border: `1px solid ${hex2rgba(colors.accent, 0.4)}`,
            borderRadius: 3, padding: "4px 10px",
            cursor: "pointer", outline: "none",
          }}
        >
          {allSkins.map(s => (
            <option key={s.id} value={s.id} style={{ background: colors.surface, color: colors.text }}>
              {s.emoji} {s.name}
            </option>
          ))}
        </select>
      </div>
    </div>
  );
}

// ── Media Window ───────────────────────────────────────────────────────────
function MediaWindow({ skin, mediaContent, onClear }) {
  const { colors, effects, fonts } = skin;
  const glowColor    = hex2rgba(colors.accent, effects.glowIntensity * 0.3);
  const bracketColor = colors.accent;
  const [hovered, setHovered] = useState(false);

  const hasMedia = mediaContent !== null;

  return (
    <div
      style={{
        flex: 1, display: "flex", alignItems: "center", justifyContent: "center",
        position: "relative", overflow: "hidden", background: colors.bg,
      }}
      onMouseEnter={() => setHovered(true)}
      onMouseLeave={() => setHovered(false)}
    >
      <div style={{
        width: "70%", aspectRatio: "16/9",
        borderRadius: 6, border: `1px solid ${colors.border}`,
        overflow: "hidden", position: "relative",
        boxShadow: `0 0 60px ${glowColor}`,
      }}>
        {hasMedia ? (
          mediaContent.type === "image-grid" ? (
            // 2x2 image grid
            <div style={{
              width: "100%", height: "100%",
              display: "grid",
              gridTemplateColumns: "1fr 1fr",
              gridTemplateRows: "1fr 1fr",
              gap: 2,
              background: "#000",
              overflow: "hidden",
            }}>
              {mediaContent.images.slice(0, 4).map((src, i) => (
                <div key={i} style={{ overflow: "hidden", position: "relative", minHeight: 0, minWidth: 0 }}>
                  <img
                    src={src}
                    alt=""
                    style={{
                      position: "absolute", inset: 0,
                      width: "100%", height: "100%",
                      objectFit: "contain",
                    }}
                  />
                </div>
              ))}
            </div>
          ) : mediaContent.text ? (
            // Web search text result — rendered as markdown
            <div style={{
              width: "100%", height: "100%",
              overflowY: "auto", padding: "20px 24px",
              background: skin.id === "morrigan"
                ? "linear-gradient(135deg, #0e0810 0%, #2d1040 100%)"
                : "linear-gradient(135deg, #080c10 0%, #0d1830 100%)",
              boxSizing: "border-box",
            }}>
              <div style={{
                fontFamily: `'${fonts.body}', monospace`,
                fontSize: 11, lineHeight: 1.8,
                color: colors.text,
              }}>
                <ReactMarkdown
                  components={{
                    h1: ({children}) => <div style={{fontSize:16, fontWeight:700, color:colors.accent, marginBottom:8}}>{children}</div>,
                    h2: ({children}) => <div style={{fontSize:14, fontWeight:700, color:colors.accent, marginBottom:6}}>{children}</div>,
                    h3: ({children}) => <div style={{fontSize:12, fontWeight:700, color:colors.accent, marginBottom:4}}>{children}</div>,
                    p:  ({children}) => <p style={{margin:"0 0 10px 0"}}>{children}</p>,
                    li: ({children}) => <li style={{marginBottom:4}}>{children}</li>,
                    ul: ({children}) => <ul style={{paddingLeft:18, marginBottom:10}}>{children}</ul>,
                    ol: ({children}) => <ol style={{paddingLeft:18, marginBottom:10}}>{children}</ol>,
                    strong: ({children}) => <strong style={{color:colors.accent}}>{children}</strong>,
                    a:  ({children}) => <span style={{color:colors.accent, textDecoration:"underline"}}>{children}</span>,
                    code: ({children}) => <code style={{background:colors.surfaceAlt, padding:"1px 4px", borderRadius:2, fontSize:10}}>{children}</code>,
                  }}
                >{mediaContent.text}</ReactMarkdown>
              </div>
            </div>
          ) : (
            // Single image result
            <img
              src={mediaContent.src}
              alt={mediaContent.caption || ""}
              style={{ width: "100%", height: "100%", objectFit: "cover" }}
            />
          )
        ) : (
          // Default — background video if defined, else skin gradient
          skin.media?.default ? (
            <video
              src={skin.media.default}
              autoPlay loop muted playsInline
              style={{ width: "100%", height: "100%", objectFit: "cover" }}
            />
          ) : (
            <div style={{
              width: "100%", height: "100%",
              background: skin.media?.gradient || colors.bg,
              display: "flex", alignItems: "center", justifyContent: "center",
            }}>
              <span style={{ fontFamily: `'${fonts.body}', monospace`, fontSize: 11, letterSpacing: "0.2em", color: "#ffffff25" }}>
                [ MEDIA CANVAS ]
              </span>
            </div>
          )
        )}

        {/* Caption bottom left */}
        {hasMedia && (
          <div style={{
            position: "absolute", bottom: 10, left: 12,
            fontFamily: `'${fonts.body}', monospace`,
            fontSize: 9, color: "#aaaaaa",
            textShadow: "0 1px 3px rgba(0,0,0,0.9)",
            letterSpacing: "0.1em",
          }}>{mediaContent.caption}</div>
        )}

        {/* Clear button bottom right — hover reveal */}
        {hasMedia && (
          <div
            onClick={onClear}
            style={{
              position: "absolute", bottom: 10, right: 12,
              fontFamily: `'${fonts.body}', monospace`,
              fontSize: 9, letterSpacing: "0.1em",
              color: "#aaaaaa",
              textShadow: "0 1px 3px rgba(0,0,0,0.9)",
              cursor: "pointer",
              opacity: hovered ? 1 : 0,
              transition: "opacity 0.2s ease",
              userSelect: "none",
            }}
          >✕ CLEAR</div>
        )}
      </div>

      {/* Corner brackets ⌜⌝⌞⌟ */}
      {[
        { top: 16,    left: 16,    borderTop: true,    borderLeft: true  },
        { top: 16,    right: 16,   borderTop: true,    borderRight: true },
        { bottom: 16, left: 16,    borderBottom: true, borderLeft: true  },
        { bottom: 16, right: 16,   borderBottom: true, borderRight: true },
      ].map((corner, i) => {
        const { borderTop, borderLeft, borderBottom, borderRight, ...pos } = corner;
        return (
          <div key={i} style={{
            position: "absolute", ...pos,
            width: 20, height: 20,
            borderTop:    borderTop    ? `2px solid ${bracketColor}` : "none",
            borderLeft:   borderLeft   ? `2px solid ${bracketColor}` : "none",
            borderBottom: borderBottom ? `2px solid ${bracketColor}` : "none",
            borderRight:  borderRight  ? `2px solid ${bracketColor}` : "none",
            opacity: effects.cornerBracketOpacity,
          }} />
        );
      })}
    </div>
  );
}

// ── Avatar Window ──────────────────────────────────────────────────────────
const EMOTIONS = ["happy", "angry", "sad", "surprised", "thinking"];

function AvatarWindow({ skin, state, emotion }) {
  const { colors, effects, fonts } = skin;
  const glow   = hex2rgba(colors.accent, effects.glowIntensity * 0.5);
  const glowIn = hex2rgba(colors.accent, effects.glowIntensity * 0.15);
  const videoRef = useRef(null);
  const [playing, setPlaying] = useState("idle");

  const idleSrc    = `/avatars/${skin.id}/idle.mp4`;
  const emotionSrc = emotion ? `/avatars/${skin.id}/${emotion}.mp4` : null;

  // Fire emotion video when emotion changes
  useEffect(() => {
    if (!emotion || !videoRef.current) return;
    const video = videoRef.current;
    setPlaying(emotion);
    video.src = `/avatars/${skin.id}/${emotion}.mp4`;
    video.loop = false;
    video.play().catch(() => {});
    const onEnded = () => {
      setPlaying("idle");
      video.src = idleSrc;
      video.loop = true;
      video.play().catch(() => {});
    };
    video.addEventListener("ended", onEnded, { once: true });
    return () => video.removeEventListener("ended", onEnded);
  }, [emotion]);

  // Start idle on mount
  useEffect(() => {
    if (!videoRef.current) return;
    videoRef.current.src = idleSrc;
    videoRef.current.loop = true;
    videoRef.current.play().catch(() => {});
  }, [skin.id]);

  const stateLabel = state === "thinking"  ? "THINKING"  :
                     state === "responding" ? "SPEAKING"  :
                     state === "listening"  ? "LISTENING" : "IDLE";

  const hasVideo = skin.avatar?.idle !== null;

  return (
    <div style={{
      flex: 1, flexShrink: 0,
      background: colors.surface,
      borderBottom: `1px solid ${colors.border}`,
      display: "flex", flexDirection: "column",
      alignItems: "center", justifyContent: "center",
      position: "relative", overflow: "hidden",
    }}>
      {hasVideo ? (
        <video
          ref={videoRef}
          muted
          playsInline
          style={{
            width: "100%", height: "100%",
            objectFit: "cover",
          }}
        />
      ) : (
        // Emoji fallback
        <div style={{
          width: 100, height: 100, borderRadius: "50%",
          border: `2px solid ${colors.accent}`,
          boxShadow: effects.avatarGlow ? `0 0 30px ${glow}, inset 0 0 30px ${glowIn}` : "none",
          background: `radial-gradient(circle at 40% 35%, ${colors.surfaceAlt}, ${colors.bg})`,
          display: "flex", alignItems: "center", justifyContent: "center",
          position: "relative",
          transition: "box-shadow 0.4s ease",
        }}>
          <span style={{ fontSize: 32 }}>{skin.emoji}</span>
          <div style={{
            position: "absolute", bottom: 6, right: 6,
            width: 11, height: 11, borderRadius: "50%",
            background: colors.accent,
            boxShadow: `0 0 8px ${colors.accent}`,
            animation: state === "idle" ? "blink 2s ease-in-out infinite" : "none",
          }} />
        </div>
      )}
      <div style={{
        position: "absolute", bottom: 8,
        fontFamily: `'${fonts.display}', sans-serif`,
        fontSize: skin.id === "morrigan" ? 10 : 11,
        fontWeight: 700, letterSpacing: "0.2em",
        color: colors.accent,
        textShadow: `0 0 10px ${glow}`,
      }}>{skin.name}</div>
      <div style={{
        position: "absolute", bottom: -2,
        fontFamily: `'${fonts.body}', monospace`,
        fontSize: 8, color: colors.textDim,
        letterSpacing: "0.1em",
      }}>{stateLabel} · v{skin.version}</div>
    </div>
  );
}

// ── Webcam Window ──────────────────────────────────────────────────────────
function WebcamWindow({ skin, enabled, videoRef }) {
  const { colors, fonts } = skin;
  const streamRef = useRef(null);
  const [live, setLive] = useState(false);
  const [error, setError] = useState(null);

  useEffect(() => {
    if (enabled) {
      navigator.mediaDevices.getUserMedia({ video: true, audio: false })
        .then(s => {
          streamRef.current = s;
          if (videoRef.current) videoRef.current.srcObject = s;
          setLive(true);
          setError(null);
        })
        .catch(e => setError(e.message));
    } else {
      streamRef.current?.getTracks().forEach(t => t.stop());
      streamRef.current = null;
      if (videoRef.current) videoRef.current.srcObject = null;
      setLive(false);
    }
    return () => streamRef.current?.getTracks().forEach(t => t.stop());
  }, [enabled]);

  return (
    <div style={{
      flex: 1, flexShrink: 0,
      background: "#060a0d",
      borderBottom: `1px solid ${colors.border}`,
      display: "flex", alignItems: "center", justifyContent: "center",
      position: "relative", overflow: "hidden",
    }}>
      {!enabled || error ? (
        <span style={{ fontFamily: `'${fonts.body}', monospace`, fontSize: 9, color: colors.textDim, letterSpacing: "0.15em" }}>
          {error ? "[ NO CAMERA ]" : "[ WEBCAM OFF ]"}
        </span>
      ) : (
        <video
          ref={videoRef}
          autoPlay
          muted
          playsInline
          style={{
            width: "100%", height: "100%",
            objectFit: "cover",
            transform: "scaleX(-1)",
          }}
        />
      )}
      <div style={{ position: "absolute", top: 8, left: 10, display: "flex", alignItems: "center", gap: 5 }}>
        <div style={{
          width: 6, height: 6, borderRadius: "50%",
          background: live ? "#ff3030" : colors.textDim,
          boxShadow: live ? "0 0 6px #ff3030" : "none",
        }} />
        <span style={{ fontFamily: `'${fonts.body}', monospace`, fontSize: 8, color: colors.textDim, letterSpacing: "0.1em" }}>
          {live ? "LIVE" : "OFF"}
        </span>
      </div>
    </div>
  );
}

// ── Chat Log ───────────────────────────────────────────────────────────────
function ChatLog({ messages, skin }) {
  const { colors, fonts } = skin;
  const endRef = useRef(null);
  useEffect(() => endRef.current?.scrollIntoView({ behavior: "smooth" }), [messages]);

  return (
    <div style={{
      flex: 2, overflowY: "auto", minHeight: 0,
      padding: "12px 14px",
      display: "flex", flexDirection: "column", gap: 10,
      borderBottom: `1px solid ${colors.border}`,
    }}>
      {messages.length === 0 && (
        <div style={{
          flex: 1, display: "flex", alignItems: "center", justifyContent: "center",
          fontFamily: `'${fonts.body}', monospace`,
          fontSize: 10, color: colors.textDim,
          letterSpacing: "0.1em", opacity: 0.5,
        }}>— no messages yet —</div>
      )}
      {messages.map((msg, i) => (
        <div key={i} style={{ display: "flex", flexDirection: "column", alignItems: msg.role === "user" ? "flex-end" : "flex-start" }}>
          <div style={{
            maxWidth: "90%", padding: "7px 11px",
            borderRadius: msg.role === "user" ? "10px 10px 2px 10px" : "10px 10px 10px 2px",
            background: msg.role === "user" ? hex2rgba(colors.accent, 0.08) : colors.surface,
            border: `1px solid ${msg.role === "user" ? hex2rgba(colors.accent, 0.25) : colors.border}`,
            fontFamily: `'${fonts.body}', monospace`,
            fontSize: 11, lineHeight: 1.6,
            color: msg.role === "user" ? colors.text : colors.textDim,
          }}>{msg.text}</div>
          <span style={{
            fontFamily: `'${fonts.body}', monospace`,
            fontSize: 8, color: colors.textDim, marginTop: 3, opacity: 0.5,
          }}>{msg.ts}</span>
        </div>
      ))}
      <div ref={endRef} />
    </div>
  );
}

// ── File helpers ───────────────────────────────────────────────────────────
const MAX_IMAGE_BYTES = 5 * 1024 * 1024;  // 5MB
const MAX_TEXT_BYTES  = 50 * 1024;         // 50KB
const MAX_PX          = 1000;

async function resizeImage(file) {
  return new Promise((resolve, reject) => {
    const img = new Image();
    const url = URL.createObjectURL(file);
    img.onload = () => {
      const { width: w, height: h } = img;
      const scale = Math.min(1, MAX_PX / Math.max(w, h));
      const canvas = document.createElement("canvas");
      canvas.width  = Math.round(w * scale);
      canvas.height = Math.round(h * scale);
      canvas.getContext("2d").drawImage(img, 0, 0, canvas.width, canvas.height);
      URL.revokeObjectURL(url);
      resolve(canvas.toDataURL("image/jpeg", 0.85).split(",")[1]);
    };
    img.onerror = reject;
    img.src = url;
  });
}

// ── Input Bar ──────────────────────────────────────────────────────────────
function InputBar({ skin, onSend, onClear, onStop, onToggleMic, micOn, disabled }) {
  const { colors, fonts } = skin;
  const [val, setVal] = useState("");
  const [attachment, setAttachment] = useState(null); // { name, type, data }
  const fileInputRef = useRef(null);

  const handleFile = async (e) => {
    const file = e.target.files?.[0];
    if (!file) return;
    e.target.value = "";

    const isImage = file.type === "image/jpeg" || file.type === "image/png";
    const isText  = ["text/plain", "text/markdown", "text/csv"].includes(file.type)
                 || file.name.endsWith(".md") || file.name.endsWith(".csv");

    if (!isImage && !isText) return;

    if (isImage) {
      if (file.size > MAX_IMAGE_BYTES) { alert("Image too large (max 5MB)"); return; }
      const b64 = await resizeImage(file);
      setAttachment({ name: file.name, type: "image", data: b64 });
    } else {
      if (file.size > MAX_TEXT_BYTES) { alert("Text file too large (max 50KB)"); return; }
      const text = await file.text();
      setAttachment({ name: file.name, type: "text", data: text });
    }
  };

  const handleKey = (e) => {
    if (e.key === "Enter" && !e.shiftKey) {
      e.preventDefault();
      if ((val.trim() || attachment) && !disabled) {
        onSend(val.trim(), attachment);
        setVal("");
        setAttachment(null);
      }
    }
  };

  const handleSend = () => {
    if ((val.trim() || attachment) && !disabled) {
      onSend(val.trim(), attachment);
      setVal("");
      setAttachment(null);
    }
  };

  return (
    <div style={{ padding: "10px 12px", background: colors.surface, display: "flex", flexDirection: "column", gap: 8, flexShrink: 0 }}>

      {/* Attachment tag */}
      {attachment && (
        <div style={{ display: "flex", alignItems: "center", gap: 6 }}>
          <div style={{
            display: "flex", alignItems: "center", gap: 6,
            background: hex2rgba(colors.accent, 0.08),
            border: `1px solid ${hex2rgba(colors.accent, 0.25)}`,
            borderRadius: 3, padding: "3px 8px",
            fontFamily: `'${fonts.body}', monospace`,
            fontSize: 9, color: colors.accent, letterSpacing: "0.1em",
          }}>
            <span>{attachment.type === "image" ? "🖼" : "📄"} {attachment.name}</span>
            <span
              onClick={() => setAttachment(null)}
              style={{ cursor: "pointer", opacity: 0.6, marginLeft: 4 }}
            >✕</span>
          </div>
        </div>
      )}

      <textarea
        value={val}
        onChange={e => setVal(e.target.value)}
        onKeyDown={handleKey}
        placeholder="Say something… (Enter to send, Shift+Enter for newline)"
        rows={2}
        disabled={disabled}
        style={{
          width: "100%", background: colors.bg,
          border: `1px solid ${colors.border}`,
          borderRadius: 4, padding: "8px 10px",
          fontFamily: `'${fonts.body}', monospace`,
          fontSize: 11, color: colors.text,
          resize: "none", outline: "none",
          boxSizing: "border-box", lineHeight: 1.5,
          opacity: disabled ? 0.5 : 1,
        }}
      />

      <input
        ref={fileInputRef}
        type="file"
        accept=".jpg,.jpeg,.png,.txt,.md,.csv"
        style={{ display: "none" }}
        onChange={handleFile}
      />

      <div style={{ display: "flex", gap: 8, alignItems: "center" }}>
        <button
          onClick={() => fileInputRef.current?.click()}
          style={iconBtn(attachment ? hex2rgba(colors.accent, 0.45) : colors.border, attachment ? colors.accent : colors.textDim)}
          title="Attach file"
        >📎</button>
        <button
          onClick={onToggleMic}
          style={iconBtn(micOn ? hex2rgba(colors.accent, 0.45) : colors.border, micOn ? colors.accent : colors.textDim)}
          title={micOn ? "Disable mic" : "Enable mic"}
        >{micOn ? "🔊" : "🔉"}</button>
        <div style={{ flex: 1 }} />
        {disabled && (
          <button onClick={onStop} style={{
            fontFamily: `'${fonts.body}', monospace`,
            fontSize: 9, letterSpacing: "0.15em",
            color: colors.accentSecondary, background: "transparent",
            border: `1px solid ${hex2rgba(colors.accentSecondary, 0.4)}`,
            borderRadius: 3, padding: "5px 14px", cursor: "pointer",
          }}>■ STOP</button>
        )}
        <button onClick={onClear} style={{
          fontFamily: `'${fonts.body}', monospace`,
          fontSize: 9, letterSpacing: "0.15em",
          color: colors.textDim, background: "transparent",
          border: `1px solid ${colors.border}`,
          borderRadius: 3, padding: "5px 14px", cursor: "pointer",
        }}>CLEAR</button>
        <button
          onClick={handleSend}
          disabled={disabled || (!val.trim() && !attachment)}
          style={{
            fontFamily: `'${fonts.body}', monospace`,
            fontSize: 9, letterSpacing: "0.15em",
            color: colors.accent,
            background: hex2rgba(colors.accent, 0.1),
            border: `1px solid ${hex2rgba(colors.accent, 0.35)}`,
            borderRadius: 3, padding: "5px 14px", cursor: "pointer",
            opacity: disabled || (!val.trim() && !attachment) ? 0.4 : 1,
          }}>SEND ↵</button>
      </div>
    </div>
  );
}

function iconBtn(border, color) {
  return {
    width: 30, height: 30, background: "transparent",
    border: `1px solid ${border}`, borderRadius: 4,
    cursor: "pointer", display: "flex",
    alignItems: "center", justifyContent: "center",
    fontSize: 14, color,
  };
}

// ── Root App ───────────────────────────────────────────────────────────────
export default function App() {
  const [skinId, setSkinId] = useState("aria");
  const [skins, setSkins] = useState({});
  const [appendix, setAppendix] = useState("");
  const [diffusionSettings, setDiffusionSettings] = useState({
    sampler_name: "LCM", scheduler: "normal",
    steps: 20, cfg_scale: 1.0, width: 800, height: 600, seed: -1
  });
  const [appState, setAppState] = useState("idle");
  const [messages, setMessages] = useState([]);
  const [history, setHistory] = useState([]);
  const [mediaContent, setMediaContent] = useState(null);
  const [emotion, setEmotion] = useState(null);
  const [tools, setTools] = useState(Object.fromEntries(TOOLS.map(t => [t.key, true])));
  const audioRef = useRef(null);
  const wsRef = useRef(null);
  const webcamVideoRef = useRef(null);
  const [micFlash, setMicFlash] = useState(false);
  const [llmReloading, setLlmReloading] = useState(false);
  const audioQueueRef = useRef(null);

  // ── Load skins, appendix, diffusion settings on mount ───────────────────
  useEffect(() => {
    loadSkins()
      .then(setSkins)
      .catch(e => console.error("Failed to load skins:", e));
    loadAppendix()
      .then(setAppendix)
      .catch(e => console.error("Failed to load appendix:", e));
    fetch("/settings/diffusion.json")
      .then(r => r.json())
      .then(setDiffusionSettings)
      .catch(() => {}); // silently use defaults if file missing
  }, []);

  const skin = skins[skinId];
  const allSkins = Object.values(skins);
  const neverUse = new Set(skin?.never_use || []);
  // Effective tools — never_use entries are always off regardless of toggle state
  const effectiveTools = skin
    ? Object.fromEntries(Object.entries(tools).map(([k, v]) => [k, neverUse.has(k) ? false : v]))
    : tools;

  const captureWebcamFrame = () => {
    const video = webcamVideoRef.current;
    if (!video || !tools.WEBCAM || video.readyState < 2) return null;
    const canvas = document.createElement("canvas");
    canvas.width = video.videoWidth;
    canvas.height = video.videoHeight;
    canvas.getContext("2d").drawImage(video, 0, 0);
    return canvas.toDataURL("image/jpeg", 0.8).split(",")[1];
  };

  // ── Voice WebSocket ──────────────────────────────────────────────────────
  useEffect(() => {
    const wsUrl = (API.replace("http", "ws")) + "/ws/voice";
    let ws;
    let reconnectTimer;

    const connect = () => {
      if (wsRef.current?.readyState === WebSocket.OPEN) return;
      ws = new WebSocket(wsUrl);
      wsRef.current = ws;
      ws.onmessage = (e) => {
        const msg = JSON.parse(e.data);
        if (msg.type === "transcript" && msg.text) {
          setMicFlash(true);
          setTimeout(() => setMicFlash(false), 2000);
          handleSendRef.current?.(msg.text);
        }
      };
      ws.onclose = () => {
        reconnectTimer = setTimeout(connect, 2000);
      };
      ws.onerror = () => ws.close();
    };

    connect();
    return () => {
      clearTimeout(reconnectTimer);
      ws?.close();
    };
  }, []);

  const setVoice = async (enabled) => {
    try {
      await fetch(`${API}/voice/${enabled ? "enable" : "disable"}`, { method: "POST" });
    } catch (e) {
      console.error("Voice toggle error:", e);
    }
  };

  const stopAudio = () => {
    if (audioRef.current) {
      audioRef.current.pause();
      audioRef.current = null;
    }
    if (audioQueueRef.current) {
      audioQueueRef.current.stop();
      audioQueueRef.current = null;
    }
    if (appState === "responding") setAppState("idle");
  };

  // Reset chat when switching skins
  const handleSwitchSkin = (id) => {
    setSkinId(id);
    setMessages([]);
    setHistory([]);
    setMediaContent(null);
    setAppState("idle");
  };

  const toggleTool = (key) => {
    if (key === "TTS") stopAudio();
    if (key === "MIC") setVoice(!tools.MIC);
    setTools(prev => ({ ...prev, [key]: !prev[key] }));
  };

  const clearConversation = () => {
    setMessages([]);
    setHistory([]);
    setMediaContent(null);
    setAppState("idle");
  };

  const handleSend = useCallback(async (text, attachment = null) => {
    if (!text.trim() && !attachment || appState !== "idle") return;
    if (!skin) return;

    const userMsg = { role: "user", text: text || `[attached: ${attachment?.name}]`, ts: nowTs() };
    setMessages(prev => [...prev, userMsg]);
    setAppState("thinking");

    try {
      const systemPrompt = buildSystemPrompt(skin, effectiveTools, appendix);

      // Attached file takes priority over webcam frame
      let imageFrame = null;
      let textAppendix = "";

      if (attachment) {
        if (attachment.type === "image") {
          imageFrame = attachment.data;
        } else {
          textAppendix = `\n\n---\n[Attached: ${attachment.name}]\n${attachment.data}`;
        }
      } else {
        imageFrame = captureWebcamFrame();
      }

      // ── Call LLM via streaming SSE ────────────────────────────────────
      let rawResponse = "";

      // Set up audio queue if TTS is on
      let audioQueue = null;
      if (effectiveTools.TTS) {
        setAppState("responding");
        audioQueue = createAudioQueue(() => {
          audioQueueRef.current = null;
          setAppState("idle");
        });
        audioQueueRef.current = audioQueue;
      }

      // Add a placeholder assistant message we'll update live
      setMessages(prev => [...prev, { role: "assistant", text: "…", ts: nowTs(), streaming: true }]);

      const streamRes = await fetch(`${API}/chat/stream`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          message: text + textAppendix,
          system_prompt: systemPrompt,
          temperature: skin.llm.temperature,
          history,
          image: imageFrame || null,
          voice: skin.tts?.voice || "af_heart",
        }),
      });

      if (!streamRes.ok) throw new Error(`Chat stream error: ${streamRes.status}`);

      const reader = streamRes.body.getReader();
      const decoder = new TextDecoder();
      let buffer = "";

      while (true) {
        const { done, value } = await reader.read();
        if (done) break;
        buffer += decoder.decode(value, { stream: true });

        // Process complete SSE messages (separated by double newline)
        const parts = buffer.split("\n\n");
        buffer = parts.pop(); // keep incomplete tail

        for (const part of parts) {
          const lines = part.trim().split("\n");
          let eventType = "message";
          let eventData = "";
          for (const line of lines) {
            if (line.startsWith("event: ")) eventType = line.slice(7).trim();
            if (line.startsWith("data: "))  eventData = line.slice(6).trim();
          }
          if (!eventData) continue;

          if (eventType === "text") {
            try {
              const { text: fullText } = JSON.parse(eventData);
              rawResponse = fullText;
              // Update the streaming message in place
              setMessages(prev => [
                ...prev.slice(0, -1),
                { role: "assistant", text: fullText, ts: nowTs(), streaming: true },
              ]);
            } catch (_) {}
          } else if (eventType === "audio" && audioQueue) {
            try {
              const { pcm } = JSON.parse(eventData);
              audioQueue.enqueue(pcm);
            } catch (_) {}
          } else if (eventType === "done") {
            audioQueue?.drain();
          } else if (eventType === "error") {
            console.error("Stream error:", eventData);
          }
        }
      }

      // Finalise the streamed message
      const { commands, clean: response, emotion: responseEmotion } = parseToolCommands(rawResponse);
      setMessages(prev => [...prev.slice(0, -1), { role: "assistant", text: response, ts: nowTs() }]);

      if (responseEmotion) {
        setEmotion(responseEmotion);
        setTimeout(() => setEmotion(null), 100);
      }

      // ── Execute tools ──────────────────────────────────────────────────
      const webCommands = commands.filter(c => c.type === "WEB");
      const bgCommands  = commands.filter(c => c.type !== "WEB");

      if (bgCommands.length > 0) {
        executeTools(bgCommands, setMediaContent, diffusionSettings, setLlmReloading);
      }

      let finalResponse = response;
      let finalHistory  = [
        ...history,
        { role: "user",      content: text     },
        { role: "assistant", content: response  },
      ];

      // WEB: execute, then feed results back to LLM for a second pass
      if (webCommands.length > 0) {
        const webResults = [];
        for (const cmd of webCommands) {
          try {
            const res = await fetch(`${API}/search`, {
              method: "POST",
              headers: { "Content-Type": "application/json" },
              body: JSON.stringify({ query: cmd.query }),
            });
            if (!res.ok) continue;
            const data = await res.json();
            if (data.response) {
              webResults.push(`[Search: "${cmd.query}"]\n${data.response}`);
              setMediaContent({ src: null, caption: `🌍 ${cmd.query}`, text: data.response });
            }
          } catch (e) {
            console.error("Web search error:", e);
          }
        }

        if (webResults.length > 0) {
          const searchContext = `Here are the web search results:\n\n${webResults.join("\n\n")}\n\nNow respond to the user incorporating this information naturally.`;
          const secondRes = await fetch(`${API}/chat`, {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({
              message: searchContext,
              system_prompt: systemPrompt,
              temperature: skin.llm.temperature,
              history: finalHistory,
            }),
          });

          if (secondRes.ok) {
            const secondData = await secondRes.json();
            const { clean: secondResponse, emotion: secondEmotion } = parseToolCommands(secondData.response);
            finalResponse = secondResponse;
            finalHistory  = [...finalHistory, { role: "user", content: searchContext }, { role: "assistant", content: secondResponse }];
            if (secondEmotion) {
              setEmotion(secondEmotion);
              setTimeout(() => setEmotion(null), 100);
            }
            setMessages(prev => [...prev.slice(0, -1), { role: "assistant", text: secondResponse, ts: nowTs() }]);
          }
        }
      }

      setHistory(finalHistory);

      // If TTS is off we go straight back to idle (audio queue handles it when on)
      if (!tools.TTS) setAppState("idle");

    } catch (err) {
      console.error(err);
      setMessages(prev => [...prev, {
        role: "assistant",
        text: `[error: ${err.message}]`,
        ts: nowTs(),
      }]);
    } finally {
      setAppState("idle");
    }
  }, [appState, history, skin, tools]);

  // Always keep ref current so WebSocket closure sees latest handleSend
  const handleSendRef = useRef(null);
  handleSendRef.current = handleSend;

  // Clock tick for status bar
  const [, setTick] = useState(0);
  useEffect(() => {
    const t = setInterval(() => setTick(n => n + 1), 1000);
    return () => clearInterval(t);
  }, []);

  // ── Loading guard — after ALL hooks ───────────────────────────────────────
  if (!skin) return (
    <div style={{ width: "100vw", height: "100vh", background: "#080c10", display: "flex", alignItems: "center", justifyContent: "center", color: "#4a6475", fontFamily: "monospace", fontSize: 12 }}>
      loading...
    </div>
  );

  return (
    <>
      <style>{`
        @import url('${buildFontUrl(skin)}');
        * { box-sizing: border-box; margin: 0; padding: 0; }
        body { background: ${skin.colors.bg}; overflow: hidden; }
        textarea { color: ${skin.colors.text}; }
        textarea::placeholder { color: ${skin.colors.textDim}; opacity: 0.6; }
        ::-webkit-scrollbar { width: 4px; }
        ::-webkit-scrollbar-track { background: transparent; }
        ::-webkit-scrollbar-thumb { background: ${skin.colors.border}; border-radius: 2px; }
        @keyframes pulse-ring {
          0%   { transform: scale(1);   opacity: 0.8; }
          100% { transform: scale(2.2); opacity: 0; }
        }
        @keyframes blink {
          0%, 100% { opacity: 1; }
          50%       { opacity: 0.2; }
        }
      `}</style>

      <GrainOverlay intensity={skin.effects.grain} />

      <div style={{
        width: "100vw", height: "100vh",
        display: "flex",
        fontFamily: `'${skin.fonts.body}', monospace`,
        color: skin.colors.text,
        background: skin.colors.bg,
        transition: "background 0.4s ease",
      }}>
        {/* LEFT (2/3) */}
        <div style={{ flex: 2, display: "flex", flexDirection: "column", borderRight: `1px solid ${skin.colors.border}`, minWidth: 0 }}>
          <HeaderBar
            skin={skin}
            onSwitchSkin={handleSwitchSkin}
            allSkins={allSkins}
            tools={tools}
            onToggleTool={toggleTool}
            neverUse={neverUse}
          />
          <MediaWindow
            skin={skin}
            mediaContent={mediaContent}
            onClear={() => setMediaContent(null)}
          />
          <StatusBar state={appState} skin={skin} micFlash={micFlash} />
        </div>

        {/* RIGHT (1/3) */}
        <div style={{ flex: 1, display: "flex", flexDirection: "column", minWidth: 0 }}>
          <AvatarWindow skin={skin} state={appState} emotion={emotion} />
          <WebcamWindow skin={skin} enabled={tools.WEBCAM} videoRef={webcamVideoRef} />
          <ChatLog messages={messages} skin={skin} />
          <InputBar
            skin={skin}
            onSend={handleSend}
            onClear={clearConversation}
            onStop={stopAudio}
            onToggleMic={() => toggleTool("MIC")}
            micOn={tools.MIC}
            disabled={appState !== "idle" || llmReloading}
          />
        </div>
      </div>
    </>
  );
}