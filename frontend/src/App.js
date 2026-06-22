// C:\mnemosyne\frontend\src\App.js
import { useState, useEffect, useRef } from "react";
import { BarChart, Bar, XAxis, YAxis, ResponsiveContainer, Cell } from "recharts";
import "./App.css";

const WS_URL = "wss://mnemosyne-8xth.onrender.com/ws/brain";
const API_URL = "https://mnemosyne-8xth.onrender.com";

const STATE_COLORS = {
  CALM: "#0984E3",
  FOCUSED: "#FDCB6E",
  AROUSED: "#E17055",
};

const LATENT_DIMS = [
  "energy", "calm", "complexity", "warmth",
  "motion", "darkness", "organic", "chaos"
];

const BAND_COLORS = {
  delta: "#6C5CE7",
  theta: "#00B894",
  alpha: "#0984E3",
  beta: "#E17055",
  gamma: "#FDCB6E",
};

function useEEGStream() {
  const [data, setData] = useState({
    state: "CALM",
    predicted: "CALM",
    confidence: 0,
    probabilities: { CALM: 100, FOCUSED: 0, AROUSED: 0 },
    latent: {
      energy: 0.1, calm: 0.9, complexity: 0.2,
      warmth: 0.65, motion: 0.1, darkness: 0.25,
      organic: 0.8, chaos: 0.05
    },
    image: "",
    generation_time: 0,
    epoch: 0,
  });
  const [connected, setConnected] = useState(false);
  const wsRef = useRef(null);

  useEffect(() => {
    const connect = () => {
      const ws = new WebSocket(WS_URL);
      wsRef.current = ws;

      ws.onopen = () => {
        setConnected(true);
        console.log("Neural link active");
      };

      ws.onmessage = (event) => {
        const msg = JSON.parse(event.data);
        if (msg.type === "update") {
          setData(msg);
        }
      };

      ws.onclose = () => {
        setConnected(false);
        setTimeout(connect, 2000);
      };

      ws.onerror = () => ws.close();
    };

    connect();
    return () => wsRef.current?.close();
  }, []);

  return { data, connected };
}

function EEGWaveform({ state }) {
  const canvasRef = useRef(null);
  const pointsRef = useRef(Array(200).fill(0));
  const frameRef = useRef(null);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext("2d");

    const animate = () => {
      const freq = state === "CALM" ? 10 :
                   state === "FOCUSED" ? 20 : 35;
      const amp = state === "CALM" ? 15 :
                  state === "FOCUSED" ? 20 : 28;

      const newVal = amp * Math.sin(Date.now() / (1000 / freq) * 0.1) +
                     (Math.random() - 0.5) * amp * 0.4;

      pointsRef.current.push(newVal);
      pointsRef.current.shift();

      ctx.clearRect(0, 0, canvas.width, canvas.height);
      ctx.strokeStyle = STATE_COLORS[state] || "#0984E3";
      ctx.lineWidth = 1.5;
      ctx.shadowBlur = 6;
      ctx.shadowColor = STATE_COLORS[state] || "#0984E3";
      ctx.beginPath();

      const step = canvas.width / pointsRef.current.length;
      const mid = canvas.height / 2;

      pointsRef.current.forEach((val, i) => {
        const x = i * step;
        const y = mid + val;
        i === 0 ? ctx.moveTo(x, y) : ctx.lineTo(x, y);
      });

      ctx.stroke();
      frameRef.current = requestAnimationFrame(animate);
    };

    animate();
    return () => cancelAnimationFrame(frameRef.current);
  }, [state]);

  return (
    <canvas
      ref={canvasRef}
      width={340}
      height={80}
      className="eeg-canvas"
    />
  );
}

function BandPowerBars({ state }) {
  const bands = ["delta", "theta", "alpha", "beta", "gamma"];

  const getPower = (band) => {
    const powers = {
      CALM:    { delta: 45, theta: 35, alpha: 85, beta: 25, gamma: 15 },
      FOCUSED: { delta: 30, theta: 40, alpha: 35, beta: 80, gamma: 45 },
      AROUSED: { delta: 25, theta: 45, alpha: 20, beta: 70, gamma: 85 },
    };
    const base = powers[state]?.[band] || 50;
    return Math.min(100, Math.max(5, base + (Math.random() - 0.5) * 10));
  };

  const data = bands.map(b => ({ name: b, value: getPower(b) }));

  return (
    <div className="band-power">
      <div className="section-label">BAND POWER</div>
      <ResponsiveContainer width="100%" height={120}>
        <BarChart data={data} margin={{ top: 5, right: 5, bottom: 5, left: -20 }}>
          <XAxis dataKey="name" tick={{ fill: "#636e72", fontSize: 10 }} />
          <YAxis domain={[0, 100]} tick={{ fill: "#636e72", fontSize: 10 }} />
          <Bar dataKey="value" radius={[3, 3, 0, 0]}>
            {data.map((entry, i) => (
              <Cell key={i} fill={BAND_COLORS[entry.name]} />
            ))}
          </Bar>
        </BarChart>
      </ResponsiveContainer>
    </div>
  );
}

function StateProbabilities({ probabilities }) {
  return (
    <div className="probabilities">
      <div className="section-label">STATE PROBABILITIES</div>
      {Object.entries(probabilities).map(([state, prob]) => (
        <div key={state} className="prob-row">
          <span className="prob-label">{state}</span>
          <div className="prob-bar-wrap">
            <div
              className="prob-bar"
              style={{
                width: `${prob}%`,
                background: STATE_COLORS[state],
              }}
            />
          </div>
          <span className="prob-value">{prob.toFixed(1)}%</span>
        </div>
      ))}
    </div>
  );
}

function LatentVector({ latent }) {
  return (
    <div className="latent-panel">
      <div className="section-label">LATENT VECTOR — 8D NEURAL SPACE</div>
      <div className="latent-grid">
        {LATENT_DIMS.map((dim) => (
          <div key={dim} className="latent-row">
            <span className="latent-label">{dim}</span>
            <div className="latent-bar-wrap">
              <div
                className="latent-bar"
                style={{ width: `${(latent[dim] || 0) * 100}%` }}
              />
            </div>
            <span className="latent-value">
              {(latent[dim] || 0).toFixed(3)}
            </span>
          </div>
        ))}
      </div>
    </div>
  );
}

function GeneratedImage({ image, state, confidence, epoch }) {
  const [displayed, setDisplayed] = useState("");
  const [fading, setFading] = useState(false);

  useEffect(() => {
    if (!image) return;
    setFading(true);
    const timer = setTimeout(() => {
      setDisplayed(image);
      setFading(false);
    }, 300);
    return () => clearTimeout(timer);
  }, [image]);

  return (
    <div className="image-panel">
      <div className="image-header">
        <span className="section-label">NEURAL VISUAL OUTPUT</span>
        <span className="epoch-count">EPOCH {epoch}</span>
      </div>
      <div className="image-wrap">
        {displayed ? (
          <img
            src={`data:image/png;base64,${displayed}`}
            alt="Neural generation"
            className={`generated-img ${fading ? "fading" : ""}`}
          />
        ) : (
          <div className="image-placeholder">
            <div className="placeholder-text">AWAITING NEURAL SIGNAL...</div>
          </div>
        )}
        <div
          className="state-overlay"
          style={{ borderColor: STATE_COLORS[state] }}
        >
          <span style={{ color: STATE_COLORS[state] }}>
            NEURAL STATE: {state}
          </span>
          <span className="conf-text">
            {confidence.toFixed(1)}% CONFIDENCE
          </span>
        </div>
      </div>
    </div>
  );
}

export default function App() {
  const { data, connected } = useEEGStream();
  const [pipelineRunning, setPipelineRunning] = useState(false);
  const [mode, setMode] = useState("CREATIVE");

  const startPipeline = async () => {
    await fetch(`${API_URL}/start`, { method: "POST" });
    setPipelineRunning(true);
  };

  const stopPipeline = async () => {
    await fetch(`${API_URL}/stop`, { method: "POST" });
    setPipelineRunning(false);
  };

  return (
    <div className="app">
      {/* Header */}
      <header className="header">
        <div className="logo">
          <span className="logo-text">MNEMOSYNE</span>
          <span className="logo-sub">Neural Latent Orchestrator</span>
        </div>
        <div className="header-center">
          <div className={`status-dot ${connected ? "online" : "offline"}`} />
          <span className="status-text">
            {connected ? "NEURAL LINK ACTIVE" : "CONNECTING..."}
          </span>
        </div>
        <div className="header-right">
          <div className="mode-selector">
            {["CREATIVE", "THERAPY", "COMMUNICATE"].map(m => (
              <button
                key={m}
                className={`mode-btn ${mode === m ? "active" : ""}`}
                onClick={() => setMode(m)}
              >
                {m}
              </button>
            ))}
          </div>
          <button
            className={`pipeline-btn ${pipelineRunning ? "stop" : "start"}`}
            onClick={pipelineRunning ? stopPipeline : startPipeline}
          >
            {pipelineRunning ? "■ STOP" : "▶ START"}
          </button>
        </div>
      </header>

      {/* Main layout */}
      <main className="main">
        {/* Left panel — EEG data */}
        <aside className="left-panel">
          <div className="brain-state-display">
            <div className="section-label">CURRENT STATE</div>
            <div
              className="state-label"
              style={{ color: STATE_COLORS[data.state] }}
            >
              {data.state}
            </div>
            <div className="predicted-label">
              PREDICTED: {data.predicted}
            </div>
          </div>

          <div className="eeg-section">
            <div className="section-label">EEG SIGNAL — CH 01</div>
            <EEGWaveform state={data.state} />
          </div>

          <BandPowerBars state={data.state} />
          <StateProbabilities probabilities={data.probabilities} />
        </aside>

        {/* Center — Generated image */}
        <section className="center-panel">
          <GeneratedImage
            image={data.image}
            state={data.state}
            confidence={data.confidence}
            epoch={data.epoch}
          />
        </section>

        {/* Right panel — Latent vector */}
        <aside className="right-panel">
          <LatentVector latent={data.latent} />
          <div className="metrics-panel">
            <div className="section-label">PIPELINE METRICS</div>
            <div className="metric-row">
              <span>Generation Time</span>
              <span className="metric-val">
                {data.generation_time?.toFixed(2)}s
              </span>
            </div>
            <div className="metric-row">
              <span>Pipeline Rate</span>
              <span className="metric-val">
                {data.generation_time
                  ? (1 / data.generation_time).toFixed(1)
                  : "0"} fps
              </span>
            </div>
            <div className="metric-row">
              <span>WebSocket</span>
              <span
                className="metric-val"
                style={{ color: connected ? "#00B894" : "#E17055" }}
              >
                {connected ? "CONNECTED" : "OFFLINE"}
              </span>
            </div>
            <div className="metric-row">
              <span>Mode</span>
              <span className="metric-val">{mode}</span>
            </div>
          </div>
        </aside>
      </main>

      {/* Bottom — Latent visualization */}
      <footer className="footer">
        <div className="footer-content">
          <span className="footer-label">
            PROJECT MNEMOSYNE v1.0 — 
            EEG → LATENT SPACE → GENERATIVE AI
          </span>
          <span className="footer-label">
            RTX 5060 · LCM SD1.5 · SVM CLASSIFIER · 
            BAND POWER FEATURES
          </span>
        </div>
      </footer>
    </div>
  );
}