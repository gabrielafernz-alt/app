import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import axios from "axios";
import {
  Upload,
  Copy,
  Check,
  Volume2,
  Square,
  Trash2,
  ImageIcon,
  Sparkles,
  ScanLine,
  RotateCcw,
  FileWarning,
} from "lucide-react";

const BACKEND_URL = process.env.REACT_APP_BACKEND_URL;
const API = `${BACKEND_URL}/api`;

const ACCEPT = "image/png,image/jpeg,image/jpg,image/webp";

// Decorative braille cells spelling "BRAILLE"
const DECOR_CELLS = [
  [1, 2],          // B
  [1, 2, 3, 5],    // R
  [1],             // A
  [2, 4],          // I
  [1, 2, 3],       // L
  [1, 2, 3],       // L
  [1, 5],          // E
];

function BrailleGlyph({ dots }) {
  const set = new Set(dots);
  return (
    <div className="braille-cell" aria-hidden="true">
      {[1, 4, 2, 5, 3, 6].map((d) => (
        <i key={d} className={set.has(d) ? "" : "off"} />
      ))}
    </div>
  );
}

function ConfidencePill({ source, confidence }) {
  const pct = Math.round((confidence || 0) * 100);
  let tone = "danger";
  let label = "Low";
  if (pct >= 75) {
    tone = "success";
    label = "High";
  } else if (pct >= 50) {
    tone = "warn";
    label = "Medium";
  }
  const sourceLabel =
    source === "cv" ? "CV pipeline"
    : source === "ai" ? "AI verifier"
    : source === "hybrid" ? "CV + AI"
    : "—";
  return (
    <div className="flex flex-wrap items-center gap-2" data-testid="confidence-pill">
      <span className={`pill ${tone}`}>{label} · {pct}%</span>
      <span className="pill info">{sourceLabel}</span>
    </div>
  );
}

export default function BrailleEase() {
  const [file, setFile] = useState(null);
  const [previewUrl, setPreviewUrl] = useState(null);
  const [dragOver, setDragOver] = useState(false);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");
  const [result, setResult] = useState(null);
  const [history, setHistory] = useState([]);
  const [copied, setCopied] = useState(false);
  const [speaking, setSpeaking] = useState(false);

  const inputRef = useRef(null);

  // Cleanup preview url
  useEffect(() => {
    return () => {
      if (previewUrl) URL.revokeObjectURL(previewUrl);
    };
  }, [previewUrl]);

  // Load history
  const fetchHistory = useCallback(async () => {
    try {
      const r = await axios.get(`${API}/translations`, { params: { limit: 10 } });
      setHistory(r.data || []);
    } catch (e) {
      // history is non-blocking
    }
  }, []);

  useEffect(() => {
    fetchHistory();
  }, [fetchHistory]);

  // TTS support detection
  const ttsSupported = typeof window !== "undefined" && "speechSynthesis" in window;

  const handleFile = (f) => {
    setError("");
    setResult(null);
    if (!f) return;
    if (!/^image\/(png|jpe?g|webp)$/i.test(f.type)) {
      setError("Unsupported file. Please upload a PNG, JPEG, or WEBP image.");
      return;
    }
    if (f.size > 12 * 1024 * 1024) {
      setError("Image too large (max 12 MB).");
      return;
    }
    setFile(f);
    if (previewUrl) URL.revokeObjectURL(previewUrl);
    setPreviewUrl(URL.createObjectURL(f));
  };

  const onDrop = (e) => {
    e.preventDefault();
    setDragOver(false);
    const f = e.dataTransfer.files?.[0];
    handleFile(f);
  };

  const onPick = (e) => handleFile(e.target.files?.[0]);

  const reset = () => {
    setFile(null);
    if (previewUrl) URL.revokeObjectURL(previewUrl);
    setPreviewUrl(null);
    setResult(null);
    setError("");
    if (inputRef.current) inputRef.current.value = "";
    stopSpeak();
  };

  const translate = async () => {
    if (!file) return;
    setLoading(true);
    setError("");
    setResult(null);
    try {
      const fd = new FormData();
      fd.append("file", file);
      const r = await axios.post(`${API}/translate`, fd, {
        headers: { "Content-Type": "multipart/form-data" },
        timeout: 60000,
      });
      setResult(r.data);
      fetchHistory();
    } catch (e) {
      const msg = e?.response?.data?.detail || e?.message || "Translation failed.";
      setError(String(msg));
    } finally {
      setLoading(false);
    }
  };

  const copyText = async () => {
    if (!result?.text) return;
    try {
      await navigator.clipboard.writeText(result.text);
      setCopied(true);
      setTimeout(() => setCopied(false), 1400);
    } catch {
      /* ignore */
    }
  };

  const speak = () => {
    if (!ttsSupported || !result?.text) return;
    window.speechSynthesis.cancel();
    const u = new SpeechSynthesisUtterance(result.text);
    u.rate = 0.95;
    u.pitch = 1;
    u.onend = () => setSpeaking(false);
    u.onerror = () => setSpeaking(false);
    setSpeaking(true);
    window.speechSynthesis.speak(u);
  };

  const stopSpeak = () => {
    if (!ttsSupported) return;
    window.speechSynthesis.cancel();
    setSpeaking(false);
  };

  const clearHistory = async () => {
    try {
      await axios.delete(`${API}/translations`);
      setHistory([]);
    } catch {
      /* ignore */
    }
  };

  const hasOutput = useMemo(() => !!(result && (result.text || result.ai_text || result.cv_text)), [result]);

  return (
    <div className="min-h-screen">
      {/* Header */}
      <header
        className="sticky top-0 z-40 bg-white border-b-2 border-black"
        data-testid="app-header"
      >
        <div className="max-w-7xl mx-auto px-5 md:px-10 py-4 flex items-center justify-between">
          <div className="flex items-center gap-3">
            <div className="flex items-center gap-1.5" aria-hidden="true">
              <span className="block w-3 h-3 rounded-full bg-black" />
              <span className="block w-3 h-3 rounded-full bg-black" />
              <span className="block w-3 h-3 rounded-full bg-black/20 border-2 border-black" />
            </div>
            <span className="font-display text-2xl md:text-3xl font-black tracking-tighter">
              BrailleEase
            </span>
          </div>
          <div className="hidden md:flex items-center gap-2 muted text-sm">
            <Sparkles size={16} />
            <span>Grade 1 Braille · CV + AI verifier</span>
          </div>
        </div>
      </header>

      {/* Hero */}
      <section className="relative">
        <div className="absolute inset-0 grid-bg pointer-events-none" aria-hidden="true" />
        <div className="relative max-w-7xl mx-auto px-5 md:px-10 pt-10 pb-6">
          <div className="flex flex-col md:flex-row md:items-end md:justify-between gap-6">
            <div className="max-w-3xl">
              <span className="pill info mb-4">
                <ScanLine size={14} /> Read · Verify · Speak
              </span>
              <h1 className="font-display text-5xl md:text-7xl font-black leading-[0.95] tracking-tighter">
                Photograph Braille.<br />
                <span className="text-[var(--accent)]">Get plain English.</span>
              </h1>
              <p className="mt-5 text-lg md:text-xl muted max-w-2xl">
                Drop an image of Grade 1 Braille. We run a deterministic
                computer-vision pass first, then ask a vision model only to
                verify — never to invent — so your translation stays honest.
              </p>
            </div>
            <div className="hidden md:flex gap-2 pb-2">
              {DECOR_CELLS.map((dots, i) => (
                <BrailleGlyph key={i} dots={dots} />
              ))}
            </div>
          </div>
        </div>
      </section>

      {/* Main grid */}
      <main className="max-w-7xl mx-auto px-5 md:px-10 py-8 grid md:grid-cols-2 gap-6 md:gap-8">
        {/* INPUT */}
        <section className="brut-card p-6 md:p-8" data-testid="input-panel">
          <header className="flex items-center justify-between mb-4">
            <h2 className="font-display text-2xl font-bold tracking-tight">Input</h2>
            {file && (
              <button
                type="button"
                onClick={reset}
                className="brut-btn text-xs"
                data-testid="reset-btn"
              >
                <RotateCcw size={14} className="inline -mt-0.5 mr-1" />
                Reset
              </button>
            )}
          </header>

          <label
            htmlFor="file-input"
            className={`brut-dropzone block w-full p-8 md:p-10 text-center cursor-pointer ${dragOver ? "dragging" : ""}`}
            onDragOver={(e) => {
              e.preventDefault();
              setDragOver(true);
            }}
            onDragLeave={() => setDragOver(false)}
            onDrop={onDrop}
            data-testid="dropzone"
          >
            {previewUrl ? (
              <div className="space-y-4">
                <img
                  src={previewUrl}
                  alt="Braille preview"
                  className="mx-auto max-h-[340px] border-2 border-black"
                  data-testid="preview-image"
                />
                <p className="text-sm muted font-mono break-all">{file?.name}</p>
              </div>
            ) : (
              <div className="space-y-3">
                <div className="flex justify-center">
                  <div className="border-2 border-black p-3 bg-white">
                    <Upload size={28} />
                  </div>
                </div>
                <p className="font-display text-xl font-bold">
                  Drop a Braille image here
                </p>
                <p className="muted text-sm">
                  or click to browse · PNG, JPEG, WEBP · max 12&nbsp;MB
                </p>
              </div>
            )}
            <input
              ref={inputRef}
              id="file-input"
              type="file"
              accept={ACCEPT}
              onChange={onPick}
              className="hidden"
              data-testid="file-input"
            />
          </label>

          {error && (
            <div className="mt-4 flex items-start gap-2 border-2 border-[var(--danger)] bg-[#FFE4E6] p-3" role="alert" data-testid="error-message">
              <FileWarning size={18} className="mt-0.5 shrink-0" />
              <p className="text-sm font-medium">{error}</p>
            </div>
          )}

          <div className="mt-6 flex flex-wrap gap-3">
            <button
              type="button"
              onClick={translate}
              disabled={!file || loading}
              className="brut-btn accent"
              data-testid="translate-btn"
            >
              {loading ? (
                <span className="flex items-center gap-2">
                  <ScanLine size={16} className="animate-pulse" />
                  Reading dots…
                </span>
              ) : (
                <span className="flex items-center gap-2">
                  <Sparkles size={16} />
                  Translate
                </span>
              )}
            </button>
            <button
              type="button"
              onClick={() => inputRef.current?.click()}
              className="brut-btn"
              data-testid="choose-file-btn"
            >
              <ImageIcon size={16} className="inline -mt-0.5 mr-1" />
              Choose file
            </button>
          </div>
        </section>

        {/* OUTPUT */}
        <section className="brut-card p-6 md:p-8" data-testid="output-panel" aria-live="polite">
          <header className="flex items-center justify-between mb-4">
            <h2 className="font-display text-2xl font-bold tracking-tight">English</h2>
            {result && <ConfidencePill source={result.source} confidence={result.confidence} />}
          </header>

          <div className="min-h-[220px] border-2 border-black bg-[#FAFAFA] p-5 md:p-6">
            {loading ? (
              <div className="h-full flex flex-col items-center justify-center gap-4 py-10">
                <div className="dot-loader" aria-label="Loading">
                  <span /><span /><span /><span /><span /><span />
                </div>
                <p className="muted font-mono text-sm">Analysing dots · verifying with AI…</p>
              </div>
            ) : hasOutput ? (
              <p className="translation-output" data-testid="translation-output">
                {result.text || "(no readable text)"}
              </p>
            ) : (
              <div className="h-full flex items-center justify-center text-center py-12 muted">
                <p className="font-mono text-sm max-w-sm">
                  Your translated text will appear here. Upload an image and press
                  <span className="font-bold"> Translate</span> to start.
                </p>
              </div>
            )}
          </div>

          {result && (
            <div className="mt-4 grid grid-cols-2 gap-3 text-xs font-mono muted" data-testid="result-meta">
              <div className="border-2 border-black p-2">
                <span className="block uppercase tracking-wider opacity-70">CV dots</span>
                <span className="text-black font-bold">{result.dot_count}</span>
              </div>
              <div className="border-2 border-black p-2">
                <span className="block uppercase tracking-wider opacity-70">Cells decoded</span>
                <span className="text-black font-bold">{result.cell_count}</span>
              </div>
              {result.cv_text && (
                <div className="col-span-2 border-2 border-black p-2">
                  <span className="block uppercase tracking-wider opacity-70">CV reading</span>
                  <span className="text-black break-words">{result.cv_text}</span>
                </div>
              )}
              {result.ai_text && (
                <div className="col-span-2 border-2 border-black p-2">
                  <span className="block uppercase tracking-wider opacity-70">AI reading</span>
                  <span className="text-black break-words">{result.ai_text}</span>
                </div>
              )}
            </div>
          )}

          <div className="mt-6 flex flex-wrap gap-3">
            <button
              type="button"
              onClick={copyText}
              disabled={!hasOutput}
              className="brut-btn"
              data-testid="copy-btn"
            >
              {copied ? (
                <span className="flex items-center gap-2"><Check size={16} /> Copied</span>
              ) : (
                <span className="flex items-center gap-2"><Copy size={16} /> Copy</span>
              )}
            </button>
            {!speaking ? (
              <button
                type="button"
                onClick={speak}
                disabled={!hasOutput || !ttsSupported}
                className="brut-btn primary"
                data-testid="speak-btn"
                title={ttsSupported ? "Read aloud" : "Speech not supported in this browser"}
              >
                <Volume2 size={16} className="inline -mt-0.5 mr-1" />
                Read aloud
              </button>
            ) : (
              <button
                type="button"
                onClick={stopSpeak}
                className="brut-btn primary"
                data-testid="stop-speak-btn"
              >
                <Square size={14} className="inline -mt-0.5 mr-1" />
                Stop
              </button>
            )}
          </div>
        </section>
      </main>

      {/* History */}
      <section className="max-w-7xl mx-auto px-5 md:px-10 pb-16">
        <div className="brut-card p-6 md:p-8" data-testid="history-panel">
          <header className="flex items-center justify-between mb-4">
            <h2 className="font-display text-2xl font-bold tracking-tight">Recent</h2>
            {history.length > 0 && (
              <button
                type="button"
                onClick={clearHistory}
                className="brut-btn text-xs"
                data-testid="clear-history-btn"
              >
                <Trash2 size={14} className="inline -mt-0.5 mr-1" />
                Clear
              </button>
            )}
          </header>
          {history.length === 0 ? (
            <p className="muted font-mono text-sm">No translations yet.</p>
          ) : (
            <ul className="divide-y-2 divide-black border-2 border-black" data-testid="history-list">
              {history.map((h) => (
                <li key={h.id} className="p-4 flex flex-col md:flex-row md:items-center md:justify-between gap-2">
                  <div className="font-mono text-sm md:text-base break-words max-w-3xl">
                    {h.text || <span className="muted">(empty)</span>}
                  </div>
                  <div className="flex items-center gap-2">
                    <ConfidencePill source={h.source} confidence={h.confidence} />
                    <span className="muted text-xs font-mono">
                      {new Date(h.created_at).toLocaleString()}
                    </span>
                  </div>
                </li>
              ))}
            </ul>
          )}
        </div>
      </section>

      <footer className="border-t-2 border-black bg-white">
        <div className="max-w-7xl mx-auto px-5 md:px-10 py-6 flex flex-col md:flex-row items-center justify-between gap-3 text-sm muted">
          <span>BrailleEase · Made for clarity, not guessing.</span>
          <span className="font-mono">Grade&nbsp;1 · English Braille</span>
        </div>
      </footer>
    </div>
  );
}
