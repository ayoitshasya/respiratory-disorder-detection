import { useCallback, useEffect, useRef, useState } from "react";
import "./LiveDevice.css";

const API = "";
const PPG_MAX = 600;   // 6 s at 100 sps
const AUD_MAX = 500;   // 10 s at 50 values/s
const POLL_MS = 250;

const css = (name) => getComputedStyle(document.documentElement).getPropertyValue(name).trim();

function push(arr, add, max) {
  for (const v of add) arr.push(v);
  if (arr.length > max) arr.splice(0, arr.length - max);
}

function prep(canvas) {
  const dpr = window.devicePixelRatio || 1;
  const w = canvas.clientWidth, h = canvas.clientHeight;
  if (!w || !h) return null;
  if (canvas.width !== Math.round(w * dpr)) { canvas.width = Math.round(w * dpr); canvas.height = Math.round(h * dpr); }
  const c = canvas.getContext("2d");
  c.setTransform(dpr, 0, 0, dpr, 0, 0);
  c.clearRect(0, 0, w, h);
  return [c, w, h];
}

function trace(c, data, n, w, h, lo, hi, color, padL) {
  if (data.length < 2) return;
  c.strokeStyle = color; c.lineWidth = 1.6; c.beginPath();
  for (let i = 0; i < data.length; i++) {
    const x = padL + ((w - padL - 4) * (i + (n - data.length))) / (n - 1);
    const y = h - 6 - ((h - 12) * (data[i] - lo)) / (hi - lo || 1);
    if (i) c.lineTo(x, y); else c.moveTo(x, y);
  }
  c.stroke();
}

export default function LiveDevice({ onCapture, status, error, audioSrc, clipName }) {
  const [conn, setConn] = useState("connecting");        // connecting | live | offline
  const [connMsg, setConnMsg] = useState("");
  const [port, setPort] = useState("");          // port the backend currently has open
  const [portDraft, setPortDraft] = useState("");
  const [ports, setPorts] = useState([]);
  const [vit, setVit] = useState(null);
  const [secs, setSecs] = useState(6);
  const [capturing, setCapturing] = useState(false);
  const [elapsed, setElapsed] = useState(0);
  const [capErr, setCapErr] = useState("");
  const [lastClip, setLastClip] = useState(null);       // { file, hr, spo2 } of the most recent capture, kept so it can be saved as a session
  const [subject, setSubject] = useState(() => { try { return localStorage.getItem("pulmoscan_subject") || "S001"; } catch { return "S001"; } });
  const [saveMsg, setSaveMsg] = useState({ ok: true, text: "" });
  const [saving, setSaving] = useState(false);
  const vitRef = useRef(null);

  const ppgCv = useRef(null), audCv = useRef(null);
  const data = useRef({ ir: [], red: [], rms: [], pk: [], sp: 0, sa: 0 });

  const draw = useCallback(() => {
    const d = data.current;
    const p = ppgCv.current && prep(ppgCv.current);
    if (p) {
      const [c, w, h] = p;
      c.strokeStyle = css("--border"); c.lineWidth = 1;
      for (let i = 1; i < 6; i++) { c.beginPath(); c.moveTo((w * i) / 6, 0); c.lineTo((w * i) / 6, h); c.stroke(); }
      for (const [arr, col] of [[d.red, css("--accent")], [d.ir, css("--red")]]) {
        if (!arr.length) continue;
        let lo = Math.min(...arr), hi = Math.max(...arr);
        if (hi - lo < 50) { const m = (hi + lo) / 2; lo = m - 25; hi = m + 25; }
        trace(c, arr, PPG_MAX, w, h, lo, hi, col, 4);
      }
    }
    const a = audCv.current && prep(audCv.current);
    if (a) {
      const [c, w, h] = a, L = 34;
      c.font = "11px system-ui"; c.textBaseline = "middle";
      for (let db = 0; db >= -100; db -= 20) {
        const y = h - 6 - ((h - 12) * (db + 100)) / 100;
        c.strokeStyle = css("--border"); c.lineWidth = 1;
        c.beginPath(); c.moveTo(L, y); c.lineTo(w, y); c.stroke();
        c.fillStyle = css("--text-3"); c.fillText(db, 2, y);
      }
      trace(c, d.pk, AUD_MAX, w, h, -100, 0, css("--amber"), L);
      trace(c, d.rms, AUD_MAX, w, h, -100, 0, css("--teal"), L);
    }
  }, []);

  // serial port the backend has open, and the ports it can see
  const loadConfig = useCallback(() => {
    fetch(`${API}/api/device/config`).then((r) => r.json())
      .then((j) => { setPort(j.port); setPortDraft((cur) => cur || j.port); setPorts(j.ports || []); })
      .catch(() => {});
  }, []);
  useEffect(() => { loadConfig(); }, [loadConfig]);

  // live polling loop (the ESP32 keeps streaming while a clip is recorded, so this never pauses)
  useEffect(() => {
    let stop = false, timer;
    const d = data.current;
    d.ir = []; d.red = []; d.rms = []; d.pk = []; d.sp = 0; d.sa = 0;

    async function tick() {
      if (!stop) {
        try {
          const res = await fetch(`${API}/api/device/live?p=${d.sp}&a=${d.sa}`, { cache: "no-store" });
          const j = await res.json();
          if (!res.ok) {
            if (j.ports) setPorts(j.ports);
            throw new Error(j.detail || j.error || `HTTP ${res.status}`);
          }
          if (stop) return;
          push(d.ir, j.ir, PPG_MAX); push(d.red, j.red, PPG_MAX);
          push(d.rms, j.rms, AUD_MAX); push(d.pk, j.pk, AUD_MAX);
          d.sp = j.pn; d.sa = j.an;
          vitRef.current = { hr: j.hr, spo2: j.spo2, finger: j.finger, ppg: j.ppg, mic: j.mic, lvl: j.lvl };
          setVit(vitRef.current);
          setConn("live"); setConnMsg("");
          draw();
        } catch (e) {
          if (!stop) { setConn("offline"); setConnMsg(e.message); }
        }
      }
      if (!stop) timer = setTimeout(tick, POLL_MS);
    }
    tick();
    return () => { stop = true; clearTimeout(timer); };
  }, [draw, port]);

  useEffect(() => {
    window.addEventListener("resize", draw);
    return () => window.removeEventListener("resize", draw);
  }, [draw]);

  async function connectPort(e) {
    e.preventDefault();
    try {
      const res = await fetch(`${API}/api/device/config`, {
        method: "PUT", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ port: portDraft }),
      });
      const j = await res.json();
      if (!res.ok) throw new Error(j.detail || j.error);
      setConn("connecting"); setPort(j.port);
    } catch (err) { setConnMsg(err.message); setConn("offline"); }
  }

  async function capture() {
    setCapErr(""); setCapturing(true); setElapsed(0);
    const t0 = Date.now();
    const timer = setInterval(() => setElapsed(Math.floor((Date.now() - t0) / 1000)), 250);
    try {
      const res = await fetch(`${API}/api/device/clip?sec=${secs}`);
      if (!res.ok) {
        const j = await res.json().catch(() => ({}));
        throw new Error(j.detail || j.error || `HTTP ${res.status}`);
      }
      const blob = await res.blob();
      const stamp = new Date().toISOString().replace(/[:.]/g, "-");
      const file = new File([blob], `esp32_${stamp}.wav`, { type: "audio/wav" });
      const v = vitRef.current;                       // vitals at the end of the recording
      setLastClip({ file, hr: v && v.hr > 0 ? v.hr : null, spo2: v && v.spo2 > 0 ? v.spo2 : null });
      setSaveMsg({ ok: true, text: "" });
      onCapture(file);
    } catch (err) {
      setCapErr(err.message);
    } finally {
      clearInterval(timer); setCapturing(false);
    }
  }

  // store the last capture in the Sessions tab (same endpoint the finished device uploads to)
  async function saveSession(e) {
    e.preventDefault();
    const code = subject.trim();
    if (!lastClip || !/^[A-Za-z0-9_.-]{1,24}$/.test(code)) {
      setSaveMsg({ ok: false, text: "Subject code: 1-24 letters, digits, '_', '.' or '-'." });
      return;
    }
    try { localStorage.setItem("pulmoscan_subject", code); } catch { /* storage unavailable: fine */ }
    setSaving(true); setSaveMsg({ ok: true, text: "" });
    const stamp = new Date().toISOString().replace(/\D/g, "").slice(0, 14);
    const meta = {
      schema: 1, session: `poc${stamp}`, device_id: "ESP32-POC", hw_rev: "poc", fw: "usb-1", model: "highres-laptop",
      subject_code: code, ts: new Date().toISOString(), status: "VALID", fs: 16000,
      n_samples: Math.floor((lastClip.file.size - 44) / 2),
      battery_pct: null, spo2: lastClip.spo2, hr: lastClip.hr, resp_rate: null, motion_ok: true, windows: [],
    };
    const form = new FormData();
    form.append("meta", new Blob([JSON.stringify(meta)], { type: "application/json" }), "meta.json");
    form.append("file", lastClip.file, "rec.wav");
    try {
      const res = await fetch(`${API}/api/sessions`, { method: "POST", body: form });
      const j = await res.json().catch(() => ({}));
      if (!res.ok) throw new Error(j.error || `HTTP ${res.status}`);
      setSaveMsg({ ok: true, text: `Saved as session #${j.session_id} for ${code} - open the Sessions tab to label it.` });
    } catch (err) {
      setSaveMsg({ ok: false, text: err.message });
    } finally {
      setSaving(false);
    }
  }

  const live = conn === "live";
  const analysing = status === "processing" || status === "viz_ready";
  const fmt = (v, dp = 0) => (v != null && v > 0 ? v.toFixed(dp) : "--");

  return (
    <section className="live">
      <div className="live-card live-bar">
        <div className="live-title">
          <span className="wp-section-title">Live device</span>
          <span className={`live-pill ${live ? "ok" : conn === "offline" ? "bad" : ""}`}>
            {live ? "connected" : conn === "offline" ? "offline" : "connecting…"}
          </span>
        </div>
        <form className="live-url" onSubmit={connectPort}>
          <label htmlFor="devport">USB port</label>
          <select id="devport" value={portDraft} onChange={(e) => setPortDraft(e.target.value)}>
            <option value="">— select —</option>
            {ports.map((p) => <option key={p.device} value={p.device}>{p.device} · {p.description}</option>)}
            {portDraft && !ports.some((p) => p.device === portDraft) && <option value={portDraft}>{portDraft}</option>}
          </select>
          <button type="button" className="ghost" onClick={loadConfig}>Refresh</button>
          <button type="submit" className="ghost" disabled={portDraft === port && live}>{portDraft ? "Connect" : "Disconnect"}</button>
        </form>
        {conn === "offline" && (
          <p className="live-help">
            {connMsg || "No data from the ESP32."} Plug the ESP32 into this laptop with a <b>data</b> USB cable, flash <b>pulmoscan_usb.ino</b>,
            make sure the <b>Arduino Serial Monitor is closed</b> (it keeps the COM port busy), then pick the port above.
          </p>
        )}
      </div>

      <div className="live-tiles">
        <div className="live-tile"><div className="k">Heart rate</div><div className="v">{fmt(vit?.hr)} <span>bpm</span></div></div>
        <div className="live-tile"><div className="k">SpO₂ (uncalibrated)</div><div className="v">{fmt(vit?.spo2)} <span>%</span></div></div>
        <div className="live-tile"><div className="k">Finger</div>
          <div className="v" style={{ color: vit?.finger ? "var(--green)" : "var(--text-2)" }}>{!vit ? "--" : !vit.ppg ? "no sensor" : vit.finger ? "detected" : "none"}</div></div>
        <div className="live-tile"><div className="k">Mic level</div><div className="v">{vit && vit.lvl > -119 ? vit.lvl.toFixed(1) : "--"} <span>dBFS</span></div></div>
        <div className="live-tile"><div className="k">Mic status</div>
          <div className="v" style={{ color: !vit ? "var(--text-2)" : vit.mic ? "var(--green)" : "var(--red)" }}>{!vit ? "--" : vit.mic ? "OK" : "NO DATA"}</div></div>
      </div>

      <div className="live-card">
        <div className="live-h"><span className="wp-section-title">PPG waveform · last 6 s</span>
          <span className="live-lg"><i style={{ background: "var(--red)" }} />IR<i style={{ background: "var(--accent)" }} />RED · each auto-scaled</span></div>
        <canvas ref={ppgCv} className="live-cv" />
      </div>

      <div className="live-card">
        <div className="live-h"><span className="wp-section-title">Microphone level · last 10 s</span>
          <span className="live-lg"><i style={{ background: "var(--teal)" }} />RMS<i style={{ background: "var(--amber)" }} />peak</span></div>
        <canvas ref={audCv} className="live-cv" />
      </div>

      <div className="live-card live-capture">
        <div>
          <span className="wp-section-title">Analyse with the model</span>
          <p className="live-help">Records a clip from the ESP32 microphone (16 kHz), then runs the same waveform, spectrogram and CNN analysis as an uploaded file — on this laptop.
            Press the sensor's microphone against the chest and stay quiet while recording.</p>
        </div>
        <div className="live-actions">
          <select value={secs} onChange={(e) => setSecs(Number(e.target.value))} disabled={capturing} aria-label="Clip length">
            <option value={3}>3 s</option><option value={6}>6 s</option><option value={10}>10 s</option>
          </select>
          <button className="action-button" onClick={capture} disabled={capturing || analysing || !live}>
            {capturing ? `Recording… ${elapsed}/${secs} s` : analysing ? "Analysing…" : "Capture & analyse"}
          </button>
        </div>
        {(capErr || (status === "error" && error)) && <div className="error-banner"><span>⚠</span> {capErr || error}</div>}
        {audioSrc && clipName?.startsWith("esp32_") && (
          <div className="live-audio"><span>{clipName}</span><audio controls src={audioSrc} /></div>
        )}
        {lastClip && (
          <form className="live-save" onSubmit={saveSession}>
            <label htmlFor="subj">Subject code</label>
            <input id="subj" value={subject} onChange={(e) => setSubject(e.target.value)} maxLength={24} />
            <button type="submit" className="ghost" disabled={saving || capturing}>{saving ? "Saving…" : "Save as session"}</button>
            {saveMsg.text && (saveMsg.ok ? <span className="live-saved">{saveMsg.text}</span> : <span className="error-banner" style={{ margin: 0 }}><span>⚠</span> {saveMsg.text}</span>)}
          </form>
        )}
      </div>
    </section>
  );
}
