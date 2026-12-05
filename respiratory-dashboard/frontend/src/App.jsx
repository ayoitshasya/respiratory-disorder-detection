import { useEffect, useState } from "react";
import UploadZone from "./components/UploadZone";
import Recorder from "./components/Recorder";
import WaveformPanel from "./components/WaveformPanel";
import SpectrogramPanel from "./components/SpectrogramPanel";
import PredictionPanel from "./components/PredictionPanel";
import MetadataBar from "./components/MetadataBar";
import StatusBadge from "./components/StatusBadge";
import SessionsView from "./components/SessionsView";
import LiveDevice from "./components/LiveDevice";
import "./App.css";

const API = "";

export default function App() {
  // "idle" | "processing" | "viz_ready" | "done" | "error"
  const [status, setStatus]         = useState("idle");
  const [vizData, setVizData]       = useState(null);   // waveforms + spectrograms
  const [prediction, setPrediction] = useState(null);   // null | { model_pending } | { predictions }
  const [errorMsg, setErrorMsg]     = useState("");
  const [currentFile, setCurrentFile] = useState(null);
  const [audioSrc, setAudioSrc] = useState(null);
  const [theme, setTheme] = useState(() => {
    if (typeof window === "undefined") return "dark";
    return window.localStorage.getItem("pulmoscan-theme") || "dark";
  });

  useEffect(() => {
    document.documentElement.classList.toggle("theme-light", theme === "light");
    document.documentElement.classList.toggle("theme-dark", theme === "dark");
    window.localStorage.setItem("pulmoscan-theme", theme);
  }, [theme]);

  useEffect(() => {
    return () => {
      if (audioSrc) URL.revokeObjectURL(audioSrc);
    };
  }, [audioSrc]);

  const toggleTheme = () => setTheme((current) => (current === "dark" ? "light" : "dark"));

  const [showRecorder, setShowRecorder] = useState(false);
  // "analyse" (upload / record one file) | "live" (ESP32 sensors + capture) | "sessions" (recordings uploaded by the device)
  const [view, setView] = useState("analyse");

  async function handleFile(file) {
    setStatus("processing");
    setVizData(null);
    setPrediction(null);
    setErrorMsg("");
    if (audioSrc) URL.revokeObjectURL(audioSrc);
    setAudioSrc(URL.createObjectURL(file));
    setCurrentFile(file);

    // ── Phase 1: always fetch visualizations ──────────────────────────────
    try {
      const form1 = new FormData();
      form1.append("file", file);
      const res1 = await fetch(`${API}/api/visualize`, { method: "POST", body: form1 });
      const d1 = await res1.json();
      if (!res1.ok || !d1.success) throw new Error(d1.error || "Visualization failed");
      setVizData(d1);
      setStatus("viz_ready");
    } catch (err) {
      setErrorMsg(err.message);
      setStatus("error");
      return;
    }

    // ── Phase 2: try model prediction (non-blocking — always resolves) ─────
    try {
      const form2 = new FormData();
      form2.append("file", file);
      const res2 = await fetch(`${API}/api/predict`, { method: "POST", body: form2 });
      const d2 = await res2.json();
      setPrediction(d2);
    } catch {
      setPrediction({ model_pending: true, message: "Prediction unavailable." });
    } finally {
      setStatus("done");
    }
  }

  const showViz = vizData && (status === "viz_ready" || status === "done");

  function analyseSessionAudio(file) {
    setView("analyse");
    handleFile(file);
  }

  return (
    <div className="app">
      <header className="app-header">
        <div className="header-left">
          <div className="logo-mark">
            <svg width="28" height="28" viewBox="0 0 28 28" fill="none">
              <circle cx="14" cy="14" r="13" stroke="var(--accent)" strokeWidth="1.5" />
              <path d="M7 14 Q10 8 14 14 Q18 20 21 14" stroke="var(--accent)" strokeWidth="1.8" fill="none" strokeLinecap="round" />
              <circle cx="14" cy="14" r="2" fill="var(--accent)" />
            </svg>
          </div>
          <div>
            <h1 className="app-title">PulmoScan</h1>
            <p className="app-subtitle">Respiratory Disease Detection</p>
          </div>
        </div>

        <nav className="nav-tabs" aria-label="Views">
          <button className={`nav-tab ${view === "analyse" ? "active" : ""}`} onClick={() => setView("analyse")}>Analyse</button>
          <button className={`nav-tab ${view === "live" ? "active" : ""}`} onClick={() => setView("live")}>Live device</button>
          <button className={`nav-tab ${view === "sessions" ? "active" : ""}`} onClick={() => setView("sessions")}>Sessions</button>
        </nav>

        <div className="header-right">
          <button className="theme-switcher" onClick={toggleTheme} aria-label={`Switch to ${theme === "dark" ? "light" : "dark"} mode`}>
            <span className="theme-switcher-icon" aria-hidden="true">
              {theme === "dark" ? "☀️" : "🌙"}
            </span>
            <span>{theme === "dark" ? "Light Mode" : "Dark Mode"}</span>
          </button>
          <button className="action-button" onClick={() => setShowRecorder(true)}>Record</button>
          <StatusBadge status={status} />
        </div>
      </header>

      <main className="app-main">
        {view === "sessions" && <SessionsView onAnalyse={analyseSessionAudio} />}
        {view === "live" && (
          <LiveDevice onCapture={handleFile} status={status} error={errorMsg} audioSrc={audioSrc} clipName={currentFile?.name} />
        )}
        {view === "analyse" && <section className="upload-section">
          <UploadZone onFile={handleFile} status={status} />
          {audioSrc && (
            <div className="audio-preview-card">
              <div className="audio-preview-row">
                <div>
                  <div className="audio-label">Loaded audio</div>
                  <div className="audio-name">{currentFile?.name || "Recorded audio"}</div>
                </div>
                <audio controls src={audioSrc} className="audio-player" />
              </div>
            </div>
          )}
          {status === "error" && (
            <div className="error-banner">
              <span>⚠</span> {errorMsg}
            </div>
          )}
        </section>}

        {(view === "analyse" || view === "live") && showViz && (
          <>
            <MetadataBar meta={vizData.metadata} />
            <WaveformPanel waveforms={vizData.waveforms} />
            <SpectrogramPanel spectrograms={vizData.spectrograms} />
            <PredictionPanel prediction={prediction} loading={status === "viz_ready"} />
          </>
        )}


        {view === "analyse" && status === "idle" && (
          <div className="idle-hint">
            Upload a <strong>.wav</strong> lung auscultation recording to begin analysis
          </div>
        )}
      </main>
      {showRecorder && (
        <Recorder
          maxSeconds={10}
          onComplete={(file) => {
            setShowRecorder(false);
            handleFile(file);
          }}
          onClose={() => setShowRecorder(false)}
        />
      )}
    </div>
  );
}
