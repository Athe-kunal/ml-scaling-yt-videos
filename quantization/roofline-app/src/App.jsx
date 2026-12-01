import { useMemo, useState } from 'react'
import { GPUS, PRECISIONS, analyse, ridge } from './roofline.js'

const COLOR = { tf32: '#94A1B2', bf16: '#8DB4FF', fp8: '#FFA866', fp4: '#FF8AC6' }
const DASH = { h100: '', gb200: '9 5' }

const W = 820, H = 500, PAD = { l: 64, r: 40, t: 20, b: 48 }
const X = [0.25, 1e5], Y = [1, 3e4]          // FLOP/byte, TFLOP/s
const lx = (v) => PAD.l + (Math.log10(v) - Math.log10(X[0])) / (Math.log10(X[1]) - Math.log10(X[0])) * (W - PAD.l - PAD.r)
const ly = (v) => H - PAD.b - (Math.log10(v) - Math.log10(Y[0])) / (Math.log10(Y[1]) - Math.log10(Y[0])) * (H - PAD.t - PAD.b)

const PRESETS = [
  { label: 'decode · batch 1', M: 1, N: 8192, K: 8192 },
  { label: 'decode · batch 64', M: 64, N: 8192, K: 8192 },
  { label: 'decode · batch 512', M: 512, N: 8192, K: 8192 },
  { label: 'prefill · 8k tokens', M: 8192, N: 8192, K: 8192 },
]

const fmt = (v, d = 0, min = d) => v.toLocaleString("en-US", { maximumFractionDigits: d, minimumFractionDigits: min })
const fmtTime = (s) => (s < 1e-3 ? `${fmt(s * 1e6, 1)} µs` : `${fmt(s * 1e3, 2)} ms`)
const pow2 = (e) => 2 ** e

function Slider({ name, exp, setExp, min, max }) {
  return (
    <label className="slider">
      <span>{name} = <b>{fmt(pow2(exp))}</b></span>
      <input type="range" min={min} max={max} step={1} value={exp} onChange={(e) => setExp(+e.target.value)} />
    </label>
  )
}

function Roof({ gpu, prec }) {
  const peak = gpu.peak[prec]
  if (peak == null) return null
  const r = ridge(gpu, prec)
  const pts = [[X[0], gpu.bw * X[0]], [r, peak], [X[1], peak]].map(([x, y]) => `${lx(x)},${ly(Math.max(y, Y[0]))}`).join(' ')
  return (
    <g>
      <polyline points={pts} fill="none" stroke={COLOR[prec]} strokeWidth={2.6} strokeDasharray={DASH[gpu.id]} />
      <line x1={lx(r)} x2={lx(r)} y1={ly(peak)} y2={H - PAD.b} stroke={COLOR[prec]} strokeOpacity={0.6} strokeDasharray="3 4" />
      <circle cx={lx(r)} cy={ly(peak)} r={3.5} fill={COLOR[prec]} />
    </g>
  )
}

/** Name · peak · ridge for every roof, at the right edge; pushed apart so close peaks never overlap. */
function RoofLabels({ gpus, precs, both }) {
  const rows = gpus.flatMap((g) => precs.filter((p) => g.peak[p.id] != null).map((p) => ({
    key: g.id + p.id, color: COLOR[p.id], y: ly(g.peak[p.id]) - 5,
    text: `${both ? g.label.split(' ')[0] + ' ' : ''}${p.label} ${fmt(g.peak[p.id])} · ridge ${fmt(ridge(g, p.id))}`,
  }))).sort((a, b) => b.y - a.y)
  rows.forEach((r, i) => { if (i) r.y = Math.min(r.y, rows[i - 1].y - 15) })
  const x = W - PAD.r - 4, cw = 7.25            // IBM Plex Mono 12px: one character ≈ 7.25px wide
  return rows.map((r) => {
    const w = r.text.length * cw + 8
    return (
      <g key={r.key}>
        <rect x={x - w + 4} y={r.y - 11} width={w} height={15} rx={3} fill="#161D29" fillOpacity={0.92} />
        <text x={x} y={r.y} fill={r.color} className="small" textAnchor="end">{r.text}</text>
      </g>
    )
  })
}

function Legend({ gpus, shown }) {
  const precs = PRECISIONS.filter((p) => shown.has(p.id) && gpus.some((g) => g.peak[p.id] != null))
  return (
    <g transform={`translate(${PAD.l + 12} ${PAD.t + 14})`} className="small">
      {precs.map((p, i) => (
        <g key={p.id} transform={`translate(${i * 78} 0)`}>
          <line x1={0} x2={18} y1={-4} y2={-4} stroke={COLOR[p.id]} strokeWidth={3} />
          <text x={24} y={0} fill={COLOR[p.id]}>{p.label}</text>
        </g>
      ))}
      {gpus.length > 1 && gpus.map((g, i) => (
        <g key={g.id} transform={`translate(${i * 150} 22)`}>
          <line x1={0} x2={26} y1={-4} y2={-4} stroke="#C7D1DD" strokeWidth={2.4} strokeDasharray={DASH[g.id]} />
          <text x={32} y={0} fill="#C7D1DD">{g.label}</text>
        </g>
      ))}
    </g>
  )
}

function Chart({ gpus, shown, shape, optsFor }) {
  const xt = [1, 10, 100, 1000, 10000, 100000], yt = [1, 10, 100, 1000, 10000]
  const precs = PRECISIONS.filter((p) => shown.has(p.id))
  const both = gpus.length > 1
  return (
    <svg viewBox={`0 0 ${W} ${H}`} className="chart">
      {xt.map((v) => <line key={'x' + v} x1={lx(v)} x2={lx(v)} y1={PAD.t} y2={H - PAD.b} className="grid" />)}
      {yt.map((v) => <line key={'y' + v} x1={PAD.l} x2={W - PAD.r} y1={ly(v)} y2={ly(v)} className="grid" />)}
      {xt.map((v) => <text key={'xl' + v} x={lx(v)} y={H - PAD.b + 20} textAnchor="middle" className="tick">{fmt(v)}</text>)}
      {yt.map((v) => <text key={'yl' + v} x={PAD.l - 8} y={ly(v) + 4} textAnchor="end" className="tick">{fmt(v)}</text>)}
      <text x={(W + PAD.l) / 2} y={H - 8} textAnchor="middle" className="axis">arithmetic intensity (FLOP / byte)</text>
      <text transform={`translate(16 ${(H - PAD.b) / 2}) rotate(-90)`} textAnchor="middle" className="axis">TFLOP/s</text>

      {gpus.map((g) => precs.map((p) => <Roof key={g.id + p.id} gpu={g} prec={p.id} />))}
      <RoofLabels gpus={gpus} precs={precs} both={both} />

      {/* the kernel: one dot per precision (intensity depends on bytes only, so it is the same x on every GPU) */}
      {precs.map((p) => {
        const runs = gpus.map((g) => analyse(g, p.id, shape, optsFor(p.id))).filter((a) => a.supported)
        if (!runs.length) return null
        const I = runs[0].intensity, top = Math.max(...runs.map((a) => a.perf))
        return (
          <g key={'k' + p.id}>
            <line x1={lx(I)} x2={lx(I)} y1={ly(top)} y2={H - PAD.b} stroke={COLOR[p.id]} strokeDasharray="1 3" />
            {runs.map((a, i) => (
              <circle key={i} cx={lx(I)} cy={ly(a.perf)} r={6} fill={COLOR[p.id]} stroke="#0A0E14" strokeWidth={2} />
            ))}
            <text x={lx(I)} y={H - PAD.b - 8 - 15 * PRECISIONS.indexOf(p)} textAnchor="middle" className="small" fill={COLOR[p.id]}>
              {fmt(I, I < 10 ? 1 : 0)}
            </text>
          </g>
        )
      })}
      <Legend gpus={gpus} shown={shown} />
    </svg>
  )
}

export default function App() {
  // ?gpu=h100|gb200|both&M=64 opens a view directly (handy for recording)
  const q = new URLSearchParams(window.location.search)
  const [gpuSel, setGpuSel] = useState(q.get('gpu') || 'h100')
  const [shown, setShown] = useState(new Set(PRECISIONS.map((p) => p.id)))
  const [mE, setME] = useState(Math.round(Math.log2(+q.get('M') || 1))), [nE, setNE] = useState(13), [kE, setKE] = useState(13)
  const [scales, setScales] = useState(true)
  const [outSame, setOutSame] = useState(false)

  const gpus = gpuSel === 'both' ? GPUS : GPUS.filter((g) => g.id === gpuSel)
  const shape = { M: pow2(mE), N: pow2(nE), K: pow2(kE) }
  const opts = useMemo(() => ({ scales }), [scales])
  const optsFor = (p) => ({ ...opts, outBytes: outSame ? PRECISIONS.find((x) => x.id === p).bytes : 2 })

  const toggle = (id) => setShown((s) => {
    const n = new Set(s)
    n.has(id) ? n.delete(id) : n.add(id)
    return n.size ? n : s
  })

  return (
    <div className="page">
      <header>
        <h1>Roofline: what lower precision buys</h1>
        <p>One GEMM, C[M×N] = A[M×K]·B[K×N]. Fewer bytes per number moves the dot right (dotted line, value on the axis); more TFLOP/s moves the ridge right.</p>
      </header>

      <div className="controls">
        <div className="group">
          {[...GPUS.map((g) => [g.id, g.label]), ['both', 'both']].map(([id, label]) => (
            <button key={id} className={gpuSel === id ? 'on' : ''} onClick={() => setGpuSel(id)}>{label}</button>
          ))}
        </div>
        <div className="group">
          {PRECISIONS.map((p) => {
            const ok = gpus.some((g) => g.peak[p.id] != null)
            return (
              <button key={p.id} disabled={!ok} className={shown.has(p.id) ? 'on' : ''} style={{ '--c': COLOR[p.id] }}
                onClick={() => toggle(p.id)} title={ok ? 'show / hide' : 'no FP4 tensor cores on Hopper'}>
                {p.label} <small>{p.bytes} B</small>
              </button>
            )
          })}
        </div>
        <div className="group">
          {PRESETS.map((p) => (
            <button key={p.label} className="ghost" onClick={() => { setME(Math.log2(p.M)); setNE(Math.log2(p.N)); setKE(Math.log2(p.K)) }}>{p.label}</button>
          ))}
        </div>
        <div className="group sliders">
          <Slider name="M (tokens)" exp={mE} setExp={setME} min={0} max={15} />
          <Slider name="N" exp={nE} setExp={setNE} min={8} max={15} />
          <Slider name="K" exp={kE} setExp={setKE} min={8} max={15} />
        </div>
        <div className="group">
          <label className="check"><input type="checkbox" checked={scales} onChange={(e) => setScales(e.target.checked)} /> FP4 carries NVFP4 scales (+1 B per 16)</label>
          <label className="check"><input type="checkbox" checked={outSame} onChange={(e) => setOutSame(e.target.checked)} /> output in the same precision (else BF16)</label>
        </div>
      </div>

      <Chart gpus={gpus} shown={shown} shape={shape} optsFor={optsFor} />

      <table>
        <thead>
          <tr><th>GPU</th><th>precision</th><th>bytes / elem</th><th>intensity</th><th>ridge</th><th>bound</th><th>TFLOP/s</th><th>time</th><th>vs BF16</th></tr>
        </thead>
        <tbody>
          {gpus.flatMap((g) => {
            const base = analyse(g, 'bf16', shape, optsFor('bf16'))
            return PRECISIONS.map((p) => {
              const a = analyse(g, p.id, shape, optsFor(p.id))
              if (!a.supported) return <tr key={g.id + p.id} className="dim"><td>{g.label}</td><td>{p.label}</td><td colSpan={7}>not supported</td></tr>
              return (
                <tr key={g.id + p.id} className={shown.has(p.id) ? '' : 'dim'} onClick={() => toggle(p.id)}>
                  <td>{g.label}</td>
                  <td style={{ color: COLOR[p.id] }}>{p.label}</td>
                  <td>{fmt(p.id === "fp4" && scales ? 0.5625 : p.bytes, 4, 0)}</td>
                  <td>{fmt(a.intensity, a.intensity < 10 ? 2 : 0)}</td>
                  <td>{fmt(a.ridge)}</td>
                  <td className={a.bound}>{a.bound}</td>
                  <td>{fmt(a.perf)}</td>
                  <td>{fmtTime(a.time)}</td>
                  <td>{fmt(base.time / a.time, 2)}×</td>
                </tr>
              )
            })
          })}
        </tbody>
      </table>
      <p className="note">
        Dense peaks (no 2:4 sparsity). H100 SXM: 3.35 TB/s HBM3. GB200: one Blackwell GPU = GB200 NVL72 totals ÷ 72, 8 TB/s HBM3e.
        Bytes = A + B read once, C written once (ideal caching).
      </p>
    </div>
  )
}
