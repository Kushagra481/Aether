import React, { useState, useMemo } from "react";
import {
  ResponsiveContainer, ComposedChart, LineChart, Line, Area, AreaChart,
  Scatter, XAxis, YAxis, CartesianGrid, Tooltip, ReferenceLine,
} from "recharts";
import {
  Wind, Thermometer, Droplets, Waves, Zap, Mountain, TrendingDown, Flame,
  Radio, Activity,
} from "lucide-react";

/* ─────────────────────────────────────────────────────────
   TOKENS
───────────────────────────────────────────────────────── */
const C = {
  ink: "#12181C",
  panel: "#1A2228",
  panelAlt: "#212B31",
  hair: "#2C383F",
  paper: "#E7E2D3",
  dim: "#8B968F",
  ember: "#E0722C",
  rust: "#C0392B",
  signal: "#4FA88F",
};

const DTYPES = [
  { key: "flood", label: "Flood", color: "#1565C0", Icon: Waves },
  { key: "earthquake", label: "Earthquake", color: "#C62828", Icon: Zap },
  { key: "landslide", label: "Landslide", color: "#F57F17", Icon: Mountain },
  { key: "dry_mass_movement", label: "Dry mass movement", color: "#6A1B9A", Icon: TrendingDown },
  { key: "wildfire", label: "Wildfire", color: "#E65100", Icon: Flame },
];

const SENSORS = [
  { key: "GAS_MQ7", label: "GAS · MQ7", unit: "ppm", Icon: Wind, mean: 150, std: 40 },
  { key: "temp", label: "TEMP", unit: "°C", Icon: Thermometer, mean: 24, std: 3 },
  { key: "humidity", label: "HUMIDITY", unit: "%RH", Icon: Droplets, mean: 60, std: 8 },
  { key: "mq2_reading", label: "GAS · MQ2", unit: "ppm", Icon: Wind, mean: 300, std: 100 },
  { key: "mq11_reading", label: "GAS · MQ11", unit: "ppm", Icon: Wind, mean: 200, std: 80 },
];

const DANGER_T = 0.75;
const WARNING_T = 0.55;

/* ─────────────────────────────────────────────────────────
   HELPERS
───────────────────────────────────────────────────────── */
function mulberry32(seed) {
  let a = seed;
  return function () {
    a |= 0; a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function z(v, mean, std) { return (v - mean) / std; }

function computeScore(r) {
  const raw =
    0.3 * z(r.GAS_MQ7, 150, 40) +
    0.3 * z(r.temp, 24, 3) +
    0.2 * z(r.mq2_reading, 300, 100) +
    0.15 * z(r.mq11_reading, 200, 80) -
    0.05 * z(r.humidity, 60, 8);
  return 1 / (1 + Math.exp(-raw / 2));
}

function levelOf(score) {
  if (score >= DANGER_T) return "DANGER";
  if (score >= WARNING_T) return "WARNING";
  return "NORMAL";
}

const levelColor = (lvl) => (lvl === "DANGER" ? C.rust : lvl === "WARNING" ? C.ember : C.signal);

/* ─────────────────────────────────────────────────────────
   SMALL PIECES
───────────────────────────────────────────────────────── */
function Readout({ label, value, unit, accent = C.paper, size = "text-3xl" }) {
  return (
    <div className="relative px-4 py-3" style={{ border: `1px solid ${C.hair}`, background: C.panel }}>
      <span className="absolute w-3 h-3" style={{ top: -1, left: -1, borderTop: `2px solid ${accent}`, borderLeft: `2px solid ${accent}` }} />
      <span className="absolute w-3 h-3" style={{ bottom: -1, right: -1, borderBottom: `2px solid ${accent}`, borderRight: `2px solid ${accent}` }} />
      <div className="font-mono uppercase tracking-widest" style={{ fontSize: 10, color: C.dim }}>{label}</div>
      <div className={`font-mono ${size} font-semibold`} style={{ color: accent, lineHeight: 1.3 }}>
        {value}
        {unit && <span className="text-sm ml-1" style={{ color: C.dim }}>{unit}</span>}
      </div>
    </div>
  );
}

function Lamp({ active, color, label }) {
  return (
    <div className="flex flex-col items-center gap-1">
      <div
        className="rounded-full"
        style={{
          width: 13, height: 13,
          background: active ? color : "transparent",
          boxShadow: active ? `0 0 9px 2px ${color}99` : "none",
          border: `1px solid ${active ? color : C.hair}`,
        }}
      />
      <div className="font-mono uppercase text-center" style={{ fontSize: 9, color: C.dim, letterSpacing: "0.04em" }}>{label}</div>
    </div>
  );
}

function Badge({ children, color }) {
  return (
    <span
      className="font-mono uppercase inline-block px-2 py-1 rounded"
      style={{ fontSize: 10, letterSpacing: "0.04em", color, border: `1px solid ${color}55`, background: `${color}14` }}
    >
      {children}
    </span>
  );
}

function ProbBar({ value, color }) {
  return (
    <div className="w-full rounded-full overflow-hidden" style={{ height: 6, background: C.hair }}>
      <div className="h-full rounded-full" style={{ width: `${Math.round(value * 100)}%`, background: color }} />
    </div>
  );
}

function Section({ eyebrow, title, children }) {
  return (
    <div className="mb-8">
      <div className="font-mono uppercase tracking-widest mb-1" style={{ fontSize: 10, color: C.dim }}>{eyebrow}</div>
      <div className="font-display text-lg font-semibold mb-3" style={{ color: C.paper }}>{title}</div>
      {children}
    </div>
  );
}

/* ─────────────────────────────────────────────────────────
   MOCK DATA
───────────────────────────────────────────────────────── */
function useSensorData() {
  return useMemo(() => {
    const rand = mulberry32(42);
    const N = 24;
    const base = { GAS_MQ7: 140, temp: 23.5, humidity: 63, mq2_reading: 270, mq11_reading: 175 };
    const final = { GAS_MQ7: 520, temp: 41.2, humidity: 58, mq2_reading: 2300, mq11_reading: 1900 };
    const history = [];
    for (let t = 0; t < N; t++) {
      const frac = t / (N - 1);
      const ramp = Math.pow(frac, 3);
      const reading = {};
      SENSORS.forEach(({ key, std }) => {
        const noise = (rand() - 0.5) * std * 0.3;
        reading[key] = Math.max(0, base[key] + (final[key] - base[key]) * ramp + noise);
      });
      const score = computeScore(reading);
      history.push({ t, ...reading, score, level: levelOf(score) });
    }
    // per-sensor boundary stats (mirrors "value at alert boundary" table)
    const boundaries = {};
    SENSORS.forEach(({ key }) => {
      const dangerVals = history.filter((h) => h.level === "DANGER").map((h) => h[key]);
      const normalVals = history.filter((h) => h.level === "NORMAL").map((h) => h[key]);
      boundaries[key] = {
        dangerMin: dangerVals.length ? Math.min(...dangerVals) : null,
        normalMax: normalVals.length ? Math.max(...normalVals) : null,
      };
    });
    return { history, boundaries, latest: history[history.length - 1] };
  }, []);
}

function useCascadeData() {
  return useMemo(() => {
    const rand = mulberry32(7);
    const countries = ["IDN", "PHL", "JPN", "TUR", "MEX", "NPL", "PER", "CHN", "USA", "ITA", "IND", "COL"];
    const nodes = [];
    let idc = 0;
    DTYPES.forEach((dt) => {
      for (let i = 0; i < 5; i++) {
        nodes.push({
          id: idc++,
          type: dt.key,
          color: dt.color,
          country: countries[Math.floor(rand() * countries.length)],
          year: 1990 + Math.floor(rand() * 29),
          x: 36 + rand() * 560,
          y: 30 + rand() * 260,
        });
      }
    });
    const edges = [];
    for (let i = 0; i < 20; i++) {
      let src = nodes[Math.floor(rand() * nodes.length)];
      let dst = nodes[Math.floor(rand() * nodes.length)];
      let tries = 0;
      while ((dst.id === src.id || dst.type === src.type) && tries < 10) {
        dst = nodes[Math.floor(rand() * nodes.length)];
        tries++;
      }
      if (dst.id === src.id) continue;
      edges.push({
        src, dst,
        relation: rand() < 0.6 ? "CausalRelation" : "EnhancingRelation",
        confidence: 0.45 + rand() * 0.53,
      });
    }
    const topLinks = [...edges].sort((a, b) => b.confidence - a.confidence).slice(0, 8);

    const iimNodes = [
      { label: "EQ · TUR ’11", tau: 4.5, init: 1.0, color: "#C62828" },
      { label: "FL · TUR ’11", tau: 6.5, init: 0.78, color: "#1565C0" },
      { label: "LS · TUR ’11", tau: 8.5, init: 0.55, color: "#F57F17" },
      { label: "DM · TUR ’12", tau: 11, init: 0.32, color: "#6A1B9A" },
    ];
    const iim = [];
    for (let t = 0; t <= 14; t++) {
      const row = { t };
      iimNodes.forEach((n, i) => {
        const noise = (rand() - 0.5) * 0.03;
        row[`n${i}`] = Math.max(0, n.init * Math.exp(-t / n.tau) + noise);
      });
      iim.push(row);
    }
    return { nodes, edges, topLinks, iimNodes, iim };
  }, []);
}

/* ─────────────────────────────────────────────────────────
   SENSOR WATCH TAB
───────────────────────────────────────────────────────── */
function SensorWatch() {
  const { history, boundaries, latest } = useSensorData();
  const [form, setForm] = useState({
    GAS_MQ7: 520, temp: 41.2, humidity: 58, mq2_reading: 2300, mq11_reading: 1900,
  });
  const result = useMemo(() => {
    const score = computeScore(form);
    return { score, level: levelOf(score) };
  }, [form]);

  return (
    <>
      <div className="flex flex-wrap items-center justify-between gap-4 mb-6">
        <div className="flex items-center gap-4">
          {SENSORS.map((s) => (
            <Lamp key={s.key} active label={s.label.replace("GAS · ", "")} color={levelColor(latest.level)} />
          ))}
        </div>
        <Readout label="Current status" value={latest.level} accent={levelColor(latest.level)} size="text-2xl" />
      </div>

      <Section eyebrow="Live feed · station 04" title="Sensor readings">
        <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-3 gap-4">
          {SENSORS.map((s) => {
            const spark = history.map((h) => ({ t: h.t, v: h[s.key] }));
            const cur = latest[s.key];
            const b = boundaries[s.key];
            const over = b.dangerMin !== null && cur >= b.dangerMin;
            return (
              <div key={s.key} className="p-4" style={{ background: C.panel, border: `1px solid ${C.hair}` }}>
                <div className="flex items-center justify-between mb-2">
                  <div className="flex items-center gap-2">
                    <s.Icon size={14} color={C.dim} />
                    <span className="font-mono uppercase tracking-widest" style={{ fontSize: 10, color: C.dim }}>{s.label}</span>
                  </div>
                  <span className="font-mono text-xs" style={{ color: over ? C.rust : C.signal }}>{over ? "OVER" : "OK"}</span>
                </div>
                <div className="font-mono text-2xl font-semibold mb-2" style={{ color: C.paper }}>
                  {cur.toFixed(1)}<span className="text-xs ml-1" style={{ color: C.dim }}>{s.unit}</span>
                </div>
                <ResponsiveContainer width="100%" height={44}>
                  <AreaChart data={spark}>
                    <Area type="monotone" dataKey="v" stroke={over ? C.rust : C.signal} fill={over ? C.rust : C.signal} fillOpacity={0.15} strokeWidth={1.5} />
                  </AreaChart>
                </ResponsiveContainer>
                {b.dangerMin !== null && (
                  <div className="font-mono mt-1" style={{ fontSize: 10, color: C.dim }}>
                    fires above ≈ {b.dangerMin.toFixed(0)} {s.unit}
                  </div>
                )}
              </div>
            );
          })}
        </div>
      </Section>

      <Section eyebrow="Anomaly model · isolation forest" title="Anomaly score over time">
        <div className="p-4" style={{ background: C.panel, border: `1px solid ${C.hair}` }}>
          <ResponsiveContainer width="100%" height={220}>
            <ComposedChart data={history} margin={{ top: 8, right: 12, left: -18, bottom: 0 }}>
              <CartesianGrid stroke={C.hair} strokeDasharray="3 3" />
              <XAxis dataKey="t" tick={{ fill: C.dim, fontSize: 10 }} tickLine={false} axisLine={{ stroke: C.hair }} />
              <YAxis domain={[0, 1]} tick={{ fill: C.dim, fontSize: 10 }} tickLine={false} axisLine={{ stroke: C.hair }} />
              <Tooltip contentStyle={{ background: C.panelAlt, border: `1px solid ${C.hair}`, fontSize: 12 }} labelStyle={{ color: C.dim }} />
              <ReferenceLine y={DANGER_T} stroke={C.rust} strokeDasharray="4 4" label={{ value: "danger", position: "insideTopRight", fill: C.rust, fontSize: 10 }} />
              <ReferenceLine y={WARNING_T} stroke={C.ember} strokeDasharray="4 4" label={{ value: "warning", position: "insideTopRight", fill: C.ember, fontSize: 10 }} />
              <Line type="monotone" dataKey="score" stroke={C.paper} strokeWidth={1.5} dot={{ r: 3, fill: (d) => levelColor(d?.level) }} isAnimationActive={false} />
              <Scatter dataKey="score" data={history} shape={(p) => (
                <circle cx={p.cx} cy={p.cy} r={3} fill={levelColor(p.payload.level)} />
              )} />
            </ComposedChart>
          </ResponsiveContainer>
        </div>
      </Section>

      <Section eyebrow="Manual check" title="Test a reading">
        <div className="p-4" style={{ background: C.panel, border: `1px solid ${C.hair}` }}>
          <div className="grid grid-cols-2 sm:grid-cols-5 gap-3 mb-4">
            {SENSORS.map((s) => (
              <label key={s.key} className="block">
                <div className="font-mono uppercase mb-1" style={{ fontSize: 9, color: C.dim }}>{s.label}</div>
                <input
                  type="number"
                  value={form[s.key]}
                  onChange={(e) => setForm({ ...form, [s.key]: parseFloat(e.target.value) || 0 })}
                  className="w-full font-mono px-2 py-1 rounded outline-none"
                  style={{ background: C.ink, border: `1px solid ${C.hair}`, color: C.paper }}
                />
              </label>
            ))}
          </div>
          <div className="flex flex-wrap items-center gap-4">
            <Readout label="Anomaly score" value={result.score.toFixed(3)} accent={levelColor(result.level)} size="text-2xl" />
            <Readout label="Alert level" value={result.level} accent={levelColor(result.level)} size="text-2xl" />
          </div>
        </div>
      </Section>
    </>
  );
}

/* ─────────────────────────────────────────────────────────
   CASCADE GRAPH TAB
───────────────────────────────────────────────────────── */
function CascadeGraph() {
  const { nodes, edges, topLinks, iimNodes, iim } = useCascadeData();

  return (
    <>
      <div className="flex flex-wrap gap-4 mb-6">
        {DTYPES.map((d) => (
          <div key={d.key} className="flex items-center gap-2">
            <d.Icon size={13} color={d.color} />
            <span className="font-mono uppercase" style={{ fontSize: 10, color: C.dim, letterSpacing: "0.03em" }}>{d.label}</span>
          </div>
        ))}
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-3 gap-6 mb-8">
        <div className="lg:col-span-2 p-4" style={{ background: C.panel, border: `1px solid ${C.hair}` }}>
          <div className="font-mono uppercase tracking-widest mb-2" style={{ fontSize: 10, color: C.dim }}>Cascade network · schematic</div>
          <svg viewBox="0 0 640 320" className="w-full h-auto">
            <defs>
              <pattern id="grid" width="24" height="24" patternUnits="userSpaceOnUse">
                <path d="M 24 0 L 0 0 0 24" fill="none" stroke={C.hair} strokeWidth="0.5" opacity="0.5" />
              </pattern>
            </defs>
            <rect width="640" height="320" fill="url(#grid)" />
            {edges.map((e, i) => (
              <line
                key={i}
                x1={e.src.x} y1={e.src.y} x2={e.dst.x} y2={e.dst.y}
                stroke={e.relation === "CausalRelation" ? C.ember : C.signal}
                strokeWidth={1}
                strokeDasharray={e.relation === "CausalRelation" ? "0" : "3 3"}
                opacity={0.45}
              />
            ))}
            {nodes.map((n) => (
              <circle key={n.id} cx={n.x} cy={n.y} r={5} fill={n.color} stroke={C.ink} strokeWidth={1} />
            ))}
          </svg>
          <div className="flex gap-6 mt-2">
            <div className="flex items-center gap-2">
              <div style={{ width: 16, height: 0, borderTop: `1px solid ${C.ember}` }} />
              <span className="font-mono" style={{ fontSize: 10, color: C.dim }}>CausalRelation</span>
            </div>
            <div className="flex items-center gap-2">
              <div style={{ width: 16, height: 0, borderTop: `1px dashed ${C.signal}` }} />
              <span className="font-mono" style={{ fontSize: 10, color: C.dim }}>EnhancingRelation</span>
            </div>
          </div>
        </div>

        <div className="p-4" style={{ background: C.panel, border: `1px solid ${C.hair}` }}>
          <div className="font-mono uppercase tracking-widest mb-3" style={{ fontSize: 10, color: C.dim }}>Snapshot</div>
          <div className="grid grid-cols-2 gap-3">
            <Readout label="Nodes" value={nodes.length} size="text-2xl" />
            <Readout label="Edges" value={edges.length} size="text-2xl" />
            <Readout label="Causal" value={edges.filter((e) => e.relation === "CausalRelation").length} accent={C.ember} size="text-2xl" />
            <Readout label="Enhancing" value={edges.filter((e) => e.relation === "EnhancingRelation").length} accent={C.signal} size="text-2xl" />
          </div>
        </div>
      </div>

      <Section eyebrow="TGNN link prediction" title="Top predicted cascade links">
        <div style={{ background: C.panel, border: `1px solid ${C.hair}` }}>
          <div className="grid" style={{ gridTemplateColumns: "1.6fr 0.8fr 1fr 1.2fr" }}>
            {["Source → target", "Country", "Relation", "Probability"].map((h) => (
              <div key={h} className="font-mono uppercase px-4 py-2" style={{ fontSize: 10, color: C.dim, borderBottom: `1px solid ${C.hair}` }}>{h}</div>
            ))}
            {topLinks.map((l, i) => {
              const srcT = DTYPES.find((d) => d.key === l.src.type);
              const dstT = DTYPES.find((d) => d.key === l.dst.type);
              return (
                <React.Fragment key={i}>
                  <div className="px-4 py-2 flex items-center gap-2" style={{ borderBottom: `1px solid ${C.hair}` }}>
                    <srcT.Icon size={13} color={srcT.color} />
                    <span className="font-mono text-sm" style={{ color: C.paper }}>{srcT.label}</span>
                    <span style={{ color: C.dim }}>→</span>
                    <dstT.Icon size={13} color={dstT.color} />
                    <span className="font-mono text-sm" style={{ color: C.paper }}>{dstT.label}</span>
                  </div>
                  <div className="px-4 py-2 font-mono text-sm flex items-center" style={{ color: C.dim, borderBottom: `1px solid ${C.hair}` }}>{l.dst.country}</div>
                  <div className="px-4 py-2 flex items-center" style={{ borderBottom: `1px solid ${C.hair}` }}>
                    <Badge color={l.relation === "CausalRelation" ? C.ember : C.signal}>{l.relation}</Badge>
                  </div>
                  <div className="px-4 py-2 flex items-center gap-2" style={{ borderBottom: `1px solid ${C.hair}` }}>
                    <div className="flex-1"><ProbBar value={l.confidence} color={l.relation === "CausalRelation" ? C.ember : C.signal} /></div>
                    <span className="font-mono text-xs" style={{ color: C.dim, width: 34 }}>{(l.confidence * 100).toFixed(0)}%</span>
                  </div>
                </React.Fragment>
              );
            })}
          </div>
        </div>
      </Section>

      <Section eyebrow="Inoperability input–output model" title="Inoperability decay from a singular event">
        <div className="p-4" style={{ background: C.panel, border: `1px solid ${C.hair}` }}>
          <ResponsiveContainer width="100%" height={200}>
            <LineChart data={iim} margin={{ top: 8, right: 12, left: -18, bottom: 0 }}>
              <CartesianGrid stroke={C.hair} strokeDasharray="3 3" />
              <XAxis dataKey="t" tick={{ fill: C.dim, fontSize: 10 }} tickLine={false} axisLine={{ stroke: C.hair }} label={{ value: "time step", position: "insideBottom", offset: -2, fill: C.dim, fontSize: 10 }} />
              <YAxis tick={{ fill: C.dim, fontSize: 10 }} tickLine={false} axisLine={{ stroke: C.hair }} />
              <Tooltip contentStyle={{ background: C.panelAlt, border: `1px solid ${C.hair}`, fontSize: 12 }} labelStyle={{ color: C.dim }} />
              {iimNodes.map((n, i) => (
                <Line key={i} type="monotone" dataKey={`n${i}`} name={n.label} stroke={n.color} strokeWidth={1.5} dot={false} isAnimationActive={false} />
              ))}
            </LineChart>
          </ResponsiveContainer>
          <div className="flex flex-wrap gap-4 mt-2">
            {iimNodes.map((n, i) => (
              <div key={i} className="flex items-center gap-2">
                <div className="rounded-full" style={{ width: 8, height: 8, background: n.color }} />
                <span className="font-mono" style={{ fontSize: 10, color: C.dim }}>{n.label}</span>
              </div>
            ))}
          </div>
        </div>
      </Section>
    </>
  );
}

/* ─────────────────────────────────────────────────────────
   APP SHELL
───────────────────────────────────────────────────────── */
export default function HazardConsole() {
  const [tab, setTab] = useState("sensors");

  return (
    <div className="min-h-screen w-full" style={{ background: C.ink }}>
      <style>{`
        @import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;500;600&family=Space+Grotesk:wght@500;600;700&display=swap');
        .font-display { font-family: 'Space Grotesk', sans-serif; }
        .font-mono { font-family: 'IBM Plex Mono', monospace; }
        input[type=number]::-webkit-inner-spin-button { opacity: 0.4; }
      `}</style>

      <div className="max-w-5xl mx-auto px-5 py-8">
        <div className="flex flex-wrap items-start justify-between gap-4 mb-8" style={{ borderBottom: `1px solid ${C.hair}`, paddingBottom: 20 }}>
          <div>
            <div className="font-mono uppercase tracking-widest mb-1 flex items-center gap-2" style={{ fontSize: 10, color: C.dim }}>
              <Radio size={12} /> GDIS · TGNN · IIM RESEARCH BUILD
            </div>
            <div className="font-display text-3xl font-semibold" style={{ color: C.paper }}>Hazard Console</div>
          </div>
          <div className="flex" style={{ border: `1px solid ${C.hair}` }}>
            <button
              onClick={() => setTab("sensors")}
              className="font-mono uppercase px-4 py-2 flex items-center gap-2"
              style={{ fontSize: 11, letterSpacing: "0.04em", color: tab === "sensors" ? C.ink : C.dim, background: tab === "sensors" ? C.paper : "transparent" }}
            >
              <Activity size={13} /> Sensor Watch
            </button>
            <button
              onClick={() => setTab("cascade")}
              className="font-mono uppercase px-4 py-2 flex items-center gap-2"
              style={{ fontSize: 11, letterSpacing: "0.04em", color: tab === "cascade" ? C.ink : C.dim, background: tab === "cascade" ? C.paper : "transparent", borderLeft: `1px solid ${C.hair}` }}
            >
              <Waves size={13} /> Cascade Graph
            </button>
          </div>
        </div>

        {tab === "sensors" ? <SensorWatch /> : <CascadeGraph />}

        <div className="font-mono mt-10 pt-4" style={{ fontSize: 10, color: C.dim, borderTop: `1px solid ${C.hair}` }}>
          Mock data for layout review — not wired to the notebook's trained models yet.
        </div>
      </div>
    </div>
  );
}
