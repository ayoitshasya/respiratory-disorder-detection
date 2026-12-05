import { useCallback, useEffect, useMemo, useState } from "react";
import "./SessionsView.css";

const API = "";
const SOUND = ["Normal", "Crackle", "Wheeze", "Both"];
const DIAG = ["Healthy", "COPD", "URTI", "Bronchiectasis", "Pneumonia", "Bronchiolitis", "Other"];
const COLORS = { Normal: "#22c55e", Crackle: "#f97316", Wheeze: "#f59e0b", Both: "#ef4444" };

async function api(path, opts) {
  const res = await fetch(`${API}${path}`, opts);
  let body = null;
  try { body = await res.json(); } catch { /* audio or empty */ }
  if (!res.ok) throw new Error(body?.error || `HTTP ${res.status}`);
  return body;
}

function fmtTime(ts) {
  if (!ts) return "";
  const d = new Date(ts);
  return d.toLocaleString(undefined, { day: "2-digit", month: "short", hour: "2-digit", minute: "2-digit" });
}

function ClassChip({ name, conf }) {
  if (!name) return <span className="chip chip-muted">no result</span>;
  const c = COLORS[name] || "#3b82f6";
  return (
    <span className="chip" style={{ color: c, borderColor: `${c}66`, background: `${c}14` }}>
      {name}{conf != null && <em> {(conf * 100).toFixed(0)}%</em>}
    </span>
  );
}

function StatusChip({ status }) {
  const cls = status === "VALID" ? "chip-ok" : status === "INVALID" ? "chip-warn" : "chip-bad";
  return <span className={`chip ${cls}`}>{status}</span>;
}

function Bars({ labels, values, colors }) {
  return (
    <div className="bars">
      {labels.map((l, i) => (
        <div className="bar-row" key={l}>
          <span className="bar-label">{l}</span>
          <span className="bar-track">
            <span className="bar-fill" style={{ width: `${Math.round((values?.[i] ?? 0) * 100)}%`, background: colors?.[l] || "var(--accent)" }} />
          </span>
          <span className="bar-val">{((values?.[i] ?? 0) * 100).toFixed(0)}%</span>
        </div>
      ))}
    </div>
  );
}

function SessionDetail({ id, onAnalyse, onChanged }) {
  const [d, setD] = useState(null);
  const [err, setErr] = useState("");
  const [busy, setBusy] = useState(false);
  const [lab, setLab] = useState({ sound: "", diag: "", clinician: "" });
  const [saved, setSaved] = useState("");

  useEffect(() => {
    let live = true;
    setD(null); setErr(""); setSaved("");
    api(`/api/sessions/${id}`).then((r) => live && setD(r)).catch((e) => live && setErr(e.message));
    return () => { live = false; };
  }, [id]);

  async function analyse() {
    setBusy(true);
    try {
      const res = await fetch(`${API}/api/sessions/${id}/audio`);
      if (!res.ok) throw new Error("audio not available");
      const blob = await res.blob();
      onAnalyse(new File([blob], `session_${id}.wav`, { type: "audio/wav" }));
    } catch (e) { setErr(e.message); } finally { setBusy(false); }
  }

  async function saveLabel(e) {
    e.preventDefault();
    setSaved(""); setErr("");
    try {
      await api(`/api/sessions/${id}/label`, {
        method: "PUT", headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          clinician_code: lab.clinician,
          sound_label: lab.sound === "" ? null : Number(lab.sound),
          diagnosis_label: lab.diag === "" ? null : Number(lab.diag),
        }),
      });
      setSaved("Label saved");
      onChanged();
      const r = await api(`/api/sessions/${id}`);
      setD(r);
    } catch (e2) { setErr(e2.message); }
  }

  if (err && !d) return <div className="error-banner"><span>⚠</span> {err}</div>;
  if (!d) return <div className="sess-empty">Loading session…</div>;
  const s = d.session, r = d.result;

  return (
    <div className="sess-detail" data-testid="session-detail">
      <div className="sd-head">
        <div>
          <p className="sd-kicker">Session {s.session_id} · device {s.device_id} (HW {s.hw_rev}, FW {s.fw_version})</p>
          <h2 className="sd-title">{s.subject_code}</h2>
          <p className="sd-sub">{fmtTime(s.started_at)} · model {s.model_name}-{s.model_version}</p>
        </div>
        <div className="sd-chips"><StatusChip status={s.status} /><ClassChip name={r.class} conf={r.confidence} /></div>
      </div>

      {s.trained_on && String(s.trained_on).toUpperCase().includes("UNTRAINED") && (
        <div className="note-banner">Model weights are untrained (demo): class and probabilities are not clinically meaningful.</div>
      )}

      <div className="sd-grid">
        <div className="sd-card">
          <h3>Vitals at capture</h3>
          <dl className="kv">
            <dt>SpO₂</dt><dd>{s.spo2_pct != null ? `${s.spo2_pct}%` : "—"}</dd>
            <dt>Heart rate</dt><dd>{s.hr_bpm != null ? `${s.hr_bpm} bpm` : "—"}</dd>
            <dt>Battery</dt><dd>{s.battery_pct != null ? `${s.battery_pct}%` : "—"}</dd>
            <dt>Motion</dt><dd>{s.motion_ok ? "still" : "movement detected"}</dd>
            <dt>Recording</dt><dd>{d.recording ? `${d.recording.duration_s.toFixed(2)} s · ${d.recording.sha256.slice(0, 10)}…` : "—"}</dd>
          </dl>
          {d.recording && <audio controls className="sd-audio" src={`${API}/api/sessions/${id}/audio`} />}
        </div>

        <div className="sd-card">
          <h3>Mean over valid windows</h3>
          {r.mean_probabilities
            ? <Bars labels={SOUND} values={SOUND.map((k) => r.mean_probabilities[k])} colors={COLORS} />
            : <p className="sess-empty small">No window passed the quality gate — nothing to classify.</p>}
          {r.diagnosis_probabilities && (
            <>
              <h3 className="mt">Diagnosis head</h3>
              <Bars labels={DIAG} values={DIAG.map((k) => r.diagnosis_probabilities[k])} />
            </>
          )}
        </div>
      </div>

      <div className="sd-card">
        <h3>Analysis windows (3.072 s, 50 % overlap)</h3>
        <table className="tbl">
          <thead><tr><th>#</th><th>Start</th><th>RMS</th><th>Clip</th><th>Quality</th><th>Top class</th><th>Normal</th><th>Crackle</th><th>Wheeze</th><th>Both</th><th>Latency</th></tr></thead>
          <tbody>
            {d.windows.map((w) => (
              <tr key={w.idx} className={w.quality_ok ? "" : "row-bad"}>
                <td>{w.idx}</td><td>{(w.start_ms / 1000).toFixed(3)} s</td><td>{w.rms_dbfs?.toFixed(1)} dBFS</td><td>{w.clip_pct?.toFixed(2)}%</td>
                <td>{w.quality_ok ? "pass" : "FAIL"}</td>
                <td>{w.top_class ? <ClassChip name={w.top_class} /> : "—"}</td>
                {[0, 1, 2, 3].map((i) => <td key={i}>{w.p ? w.p[i].toFixed(3) : "—"}</td>)}
                <td>{w.latency_ms != null ? `${w.latency_ms.toFixed(1)} ms` : "—"}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>

      <div className="sd-grid">
        <form className="sd-card" onSubmit={saveLabel}>
          <h3>Clinician label (ground truth)</h3>
          <label>Sound
            <select value={lab.sound} onChange={(e) => setLab({ ...lab, sound: e.target.value })}>
              <option value="">—</option>{SOUND.map((n, i) => <option key={n} value={i}>{n}</option>)}
            </select>
          </label>
          <label>Diagnosis
            <select value={lab.diag} onChange={(e) => setLab({ ...lab, diag: e.target.value })}>
              <option value="">—</option>{DIAG.map((n, i) => <option key={n} value={i}>{n}</option>)}
            </select>
          </label>
          <label>Clinician code
            <input value={lab.clinician} placeholder="DR-01" onChange={(e) => setLab({ ...lab, clinician: e.target.value })} />
          </label>
          <div className="form-row">
            <button className="action-button" type="submit">Save label</button>
            {saved && <span className="ok-text">{saved}</span>}
            {err && <span className="bad-text">{err}</span>}
          </div>
          {d.labels.length > 0 && (
            <p className="sd-sub">Latest: {d.labels[0].sound_label != null ? SOUND[d.labels[0].sound_label] : "—"} / {d.labels[0].diagnosis_label != null ? DIAG[d.labels[0].diagnosis_label] : "—"} by {d.labels[0].clinician_code}</p>
          )}
        </form>
        <div className="sd-card">
          <h3>Full analysis</h3>
          <p className="sd-sub">Send this recording through the dashboard pipeline (waveform, spectrogram and the server model) exactly as an uploaded file.</p>
          <button className="action-button" type="button" onClick={analyse} disabled={busy || !d.recording}>{busy ? "Loading…" : "Analyse in dashboard"}</button>
        </div>
      </div>
    </div>
  );
}

export default function SessionsView({ onAnalyse }) {
  const [rows, setRows] = useState(null);
  const [err, setErr] = useState("");
  const [sel, setSel] = useState(null);
  const [subject, setSubject] = useState("");
  const [status, setStatus] = useState("");

  const load = useCallback(() => {
    const q = new URLSearchParams();
    if (subject) q.set("subject_code", subject);
    if (status) q.set("status", status);
    api(`/api/sessions?${q}`).then((r) => { setRows(r.sessions); setErr(""); }).catch((e) => setErr(e.message));
  }, [subject, status]);

  useEffect(() => { load(); }, [load]);
  const first = useMemo(() => (rows && rows.length ? rows[0].session_id : null), [rows]);
  useEffect(() => { if (sel == null && first != null) setSel(first); }, [first, sel]);

  return (
    <div className="sessions">
      <section className="sess-list">
        <div className="sl-head">
          <h2>Device sessions</h2>
          <button className="ghost" onClick={load} title="Reload">↻ Refresh</button>
        </div>
        <div className="sl-filters">
          <input placeholder="Subject code" value={subject} onChange={(e) => setSubject(e.target.value)} aria-label="Filter by subject code" />
          <select value={status} onChange={(e) => setStatus(e.target.value)} aria-label="Filter by status">
            <option value="">All status</option><option>VALID</option><option>INVALID</option><option>FAULT</option>
          </select>
        </div>
        {err && <div className="error-banner"><span>⚠</span> Backend not reachable: {err}</div>}
        {rows && rows.length === 0 && !err && (
          <div className="sess-empty">No sessions yet.<br />Import the SD card with <code>device_sim/import_sd.py</code> or POST to <code>/api/sessions</code>.</div>
        )}
        <ul className="sl-items">
          {(rows || []).map((r) => (
            <li key={r.session_id}>
              <button className={`sl-item ${sel === r.session_id ? "active" : ""}`} onClick={() => setSel(r.session_id)}>
                <span className="sl-top"><strong>#{r.session_id} · {r.subject_code}</strong><StatusChip status={r.status} /></span>
                <span className="sl-mid"><ClassChip name={r.class} conf={r.confidence} />{r.label && <span className="chip chip-label">label {r.label}</span>}</span>
                <span className="sl-bot">{fmtTime(r.started_at)} · {r.n_valid}/{r.n_windows} windows{r.spo2_pct != null ? ` · SpO₂ ${r.spo2_pct}%` : ""}</span>
              </button>
            </li>
          ))}
        </ul>
      </section>
      <section className="sess-main">
        {sel != null ? <SessionDetail key={sel} id={sel} onAnalyse={onAnalyse} onChanged={load} /> : <div className="sess-empty">Select a session</div>}
      </section>
    </div>
  );
}
