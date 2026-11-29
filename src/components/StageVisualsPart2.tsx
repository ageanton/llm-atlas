import { useEffect, useMemo, useState } from 'react';
import type { VisualId } from '../content/sections';
import type {
  AblationConfig,
  ActiveLayerTrace,
  EngineTraceResult,
  TokenizerData,
} from '../engine/types';
import {
  hasActiveAblation,
  isHeadDisabled,
  toggleAttnBlock,
  toggleHeadDisabled,
  toggleLayerDisabled,
  toggleMlpBlock,
} from '../state/bookState';
import {
  divergingColor,
  formatNum,
  formatToken,
  formatTokenExplicit,
} from '../utils/math';
import {
  computeManualWeightLandscape,
  computePerTokenLoss,
  computeSampledDistribution,
  countActiveNeurons,
  FRONTIER_DIFFS,
  geluTanh,
  sampleFromDistribution,
  SCALE_STOPS,
  type TrainingReplayData,
} from '../utils/pass3Math';
import { VectorBarcode } from './StageVisualsPart1';

const SQRT_2_OVER_PI = Math.sqrt(2.0 / Math.PI);

function geluDerivative(x: number): number {
  const u = SQRT_2_OVER_PI * (x + 0.044715 * x * x * x);
  const t = Math.tanh(u);
  const du = SQRT_2_OVER_PI * (1 + 3 * 0.044715 * x * x);
  return 0.5 * (1 + t) + 0.5 * x * (1 - t * t) * du;
}

export interface Part2VisualProps {
  visualId: VisualId;
  layer: number;
  queryIdx: number;
  ablation: AblationConfig;
  baseline: EngineTraceResult;
  activeTrace: EngineTraceResult;
  tokenizer: TokenizerData;
  wteWeights: Float32Array | null;
  replay: TrainingReplayData | null;
  temperature: number;
  topK: number;
  topP: number;
  busy: boolean;
  onSelectQuery: (idx: number) => void;
  onSelectLayer: (layer: number) => void;
  onChangeAblation: (next: AblationConfig) => void;
  onChangeSampling: (patch: { temperature?: number; topK?: number; topP?: number }) => void;
  onStepAutoregressive: () => void;
  onLoadPrompt: (text: string) => void;
}

export function StageVisualsPart2(props: Part2VisualProps) {
  switch (props.visualId) {
    case 'v8-mlp-and-gate':
      return <Sec8MlpAndGate />;
    case 'v8-mlp-512':
      return (
        <Sec8Mlp512
          layer={props.layer}
          queryIdx={props.queryIdx}
          traceRes={props.activeTrace}
          onSelectLayer={props.onSelectLayer}
          onSelectQuery={props.onSelectQuery}
        />
      );
    case 'v8-moe-router':
      return (
        <Sec8MoeRouter
          traceRes={props.activeTrace}
          queryIdx={props.queryIdx}
          onSelectQuery={props.onSelectQuery}
        />
      );
    case 'v9-logit-lens':
      return (
        <Sec9LogitLens
          traceRes={props.activeTrace}
          tokenizer={props.tokenizer}
        />
      );
    case 'v10-lm-head':
      return (
        <Sec10LmHead
          traceRes={props.activeTrace}
          tokenizer={props.tokenizer}
        />
      );
    case 'v11-logit-processors':
      return (
        <Sec11LogitProcessors
          traceRes={props.activeTrace}
          tokenizer={props.tokenizer}
          temperature={props.temperature}
          onChangeTemperature={(t) => props.onChangeSampling({ temperature: t })}
        />
      );
    case 'v12-sampling-stop':
      return (
        <Sec12SamplingStop
          traceRes={props.activeTrace}
          tokenizer={props.tokenizer}
          temperature={props.temperature}
          topK={props.topK}
          topP={props.topP}
          onChangeSampling={props.onChangeSampling}
        />
      );
    case 'v13-loop-kv':
      return (
        <Sec13LoopAndKv
          traceRes={props.activeTrace}
          busy={props.busy}
          onStep={props.onStepAutoregressive}
        />
      );
    case 'v14-detok-buffer':
      return <Sec14DetokBuffer />;
    case 'v15-loss-valley':
      return (
        <Sec15LossValley
          baseline={props.baseline}
          tokenizer={props.tokenizer}
          wteWeights={props.wteWeights}
        />
      );
    case 'v15-chain-rule':
      return <Sec15ChainRule />;
    case 'v15-training-replay':
      return (
        <Sec15TrainingReplay
          replay={props.replay}
          onLoadPrompt={props.onLoadPrompt}
        />
      );
    case 'v16-ablation':
      return (
        <Sec16AblationBoard
          baseline={props.baseline}
          activeTrace={props.activeTrace}
          ablation={props.ablation}
          tokenizer={props.tokenizer}
          onChangeAblation={props.onChangeAblation}
        />
      );
    case 'v16-scale-diff':
      return <Sec16ScaleDiff />;
    case 'v17-post-training':
      return <Sec17PostTraining />;
    default:
      return null;
  }
}

/* ============================================================================
 * SEC 8A: INTERACTIVE "RIVER + BANK" AND-GATE NEURON ON THE GELU CURVE
 * ========================================================================== */
function Sec8MlpAndGate() {
  const [hasRiver, setHasRiver] = useState(true);
  const [hasBank, setHasBank] = useState(true);
  const [manualX, setManualX] = useState<number | null>(null);
  const [showRefs, setShowRefs] = useState(true);

  const computedX = (hasRiver ? 1.45 : 0) + (hasBank ? 1.45 : 0) - 1.55;
  const x = manualX ?? computedX;
  const y = geluTanh(x);
  const slope = geluDerivative(x);
  const fired = y > 0.25;

  const W = 440;
  const H = 225;
  const pad = 28;
  const sx = (v: number) => pad + ((v + 3.2) / 6.4) * (W - pad * 2);
  const sy = (v: number) => H - pad - ((v + 0.9) / 4.2) * (H - pad * 2);

  const curveD = useMemo(() => {
    const pts: string[] = [];
    for (let i = 0; i <= 72; i++) {
      const xv = -3.2 + (i / 72) * 6.4;
      pts.push(`${i === 0 ? 'M' : 'L'} ${sx(xv).toFixed(1)} ${sy(geluTanh(xv)).toFixed(1)}`);
    }
    return pts.join(' ');
  }, []);

  const dx = 0.95;

  return (
    <div className="draft-stack">
      <div className="draft-card">
        <div className="draft-head">
          <div>
            <div className="draft-kicker">Why Attention Alone Cannot Compute an AND Rule</div>
            <h2 className="draft-title">One MLP Neuron Acting as a Soft “river ∧ bank” Gate</h2>
          </div>
          <button
            type="button"
            className={`mini-btn ${showRefs ? 'is-active' : ''}`}
            onClick={() => setShowRefs((v) => !v)}
          >
            {showRefs ? 'Hide Linear / ReLU' : 'Show Linear / ReLU'}
          </button>
        </div>

        <div className="and-gate-row">
          <div className="and-inputs">
            <div className="rt-label">1. Features present on token card</div>
            <button
              type="button"
              className={`gate-toggle ${hasRiver ? 'is-on' : ''}`}
              onClick={() => {
                setManualX(null);
                setHasRiver((v) => !v);
              }}
            >
              <span>Clue A: “river” (+1.45)</span>
              <span className="mono">{hasRiver ? 'ON' : 'OFF'}</span>
            </button>
            <button
              type="button"
              className={`gate-toggle ${hasBank ? 'is-on' : ''}`}
              onClick={() => {
                setManualX(null);
                setHasBank((v) => !v);
              }}
            >
              <span>Clue B: “bank” (+1.45)</span>
              <span className="mono">{hasBank ? 'ON' : 'OFF'}</span>
            </button>
            <div className="gate-bias mono">Threshold offset: −1.55 → pre-GELU x = {x.toFixed(2)}</div>
            <div className={`gate-out mono ${fired ? 'is-fired' : ''}`}>
              {fired
                ? `FIRED (y = ${y.toFixed(2)}) → W_down writes: +water, +fishing`
                : `SUPPRESSED (y = ${y.toFixed(2)}) → writes nothing onto highway`}
            </div>
          </div>

          <div className="and-plot">
            <svg viewBox={`0 0 ${W} ${H}`} className="draft-svg" role="img" aria-label="GELU curve with interactive AND-gate dot">
              <line x1={pad} y1={sy(0)} x2={W - pad} y2={sy(0)} stroke="#cbd5e1" strokeWidth="1.2" />
              <line x1={sx(0)} y1={pad} x2={sx(0)} y2={H - pad} stroke="#cbd5e1" strokeWidth="1.2" />
              {showRefs && (
                <>
                  <line x1={sx(-0.9)} y1={sy(-0.9)} x2={sx(3.2)} y2={sy(3.2)} stroke="#94a3b8" strokeWidth="1.2" strokeDasharray="4 4" />
                  <polyline
                    points={`${sx(-3.2)},${sy(0)} ${sx(0)},${sy(0)} ${sx(3.2)},${sy(3.2)}`}
                    fill="none"
                    stroke="#f59e0b"
                    strokeWidth="1.3"
                    strokeDasharray="3 3"
                    opacity="0.7"
                  />
                </>
              )}
              <path d={curveD} fill="none" stroke="#1d4ed8" strokeWidth="2.8" />
              <line
                x1={sx(x - dx)}
                y1={sy(y - slope * dx)}
                x2={sx(x + dx)}
                y2={sy(y + slope * dx)}
                stroke="#0f766e"
                strokeWidth="2"
              />
              <circle cx={sx(x)} cy={sy(y)} r="6.5" fill={fired ? '#d97706' : '#64748b'} stroke="#ffffff" strokeWidth="2" />
            </svg>
            <div className="bpe-scrubber-row" style={{ marginTop: 6 }}>
              <div className="p2d-metric-row mono">
                <span>x = {x.toFixed(2)}</span>
                <span>GELU(x) = {y.toFixed(3)}</span>
                <span style={{ color: '#0f766e' }}>GELU'(x) = {slope.toFixed(3)}</span>
              </div>
              <input
                type="range"
                min={-3.0}
                max={3.0}
                step={0.05}
                value={x}
                onChange={(e) => setManualX(Number(e.target.value))}
                aria-label="Probe GELU x"
              />
            </div>
          </div>
        </div>
      </div>
    </div>
  );
}

/* ============================================================================
 * SEC 8B: REAL 512-NEURON SPARSITY GRID + CROSS-TOKEN INSPECTOR
 * ========================================================================== */
function Sec8Mlp512({
  layer,
  queryIdx,
  traceRes,
  onSelectLayer,
  onSelectQuery,
}: {
  layer: number;
  queryIdx: number;
  traceRes: EngineTraceResult;
  onSelectLayer: (l: number) => void;
  onSelectQuery: (idx: number) => void;
}) {
  const [pickedNeuron, setPickedNeuron] = useState<number | null>(null);
  const lt = traceRes.trace.layers[layer];
  const active: ActiveLayerTrace | null = lt.skipped ? null : lt;
  const hiddenRow = active ? active.mlp.hidden[queryIdx] : null;

  const topNeuron = useMemo(() => {
    if (!hiddenRow) return 0;
    let best = 0;
    for (let i = 1; i < hiddenRow.length; i++) if (hiddenRow[i] > hiddenRow[best]) best = i;
    return best;
  }, [hiddenRow]);

  const neuronIdx = pickedNeuron ?? topNeuron;
  const maxAbs = useMemo(() => {
    if (!hiddenRow) return 1;
    let m = 1e-5;
    for (const v of hiddenRow) m = Math.max(m, Math.abs(v));
    return m;
  }, [hiddenRow]);

  const crossToken = useMemo(() => {
    if (!active) return [];
    return traceRes.tokens.map((t, i) => ({
      i,
      text: formatToken(t.text),
      val: active.mlp.hidden[i][neuronIdx] ?? 0,
    }));
  }, [active, traceRes.tokens, neuronIdx]);

  const maxCross = useMemo(() => {
    let m = 0.25;
    for (const item of crossToken) m = Math.max(m, Math.abs(item.val));
    return m;
  }, [crossToken]);

  const firing = hiddenRow ? countActiveNeurons(hiddenRow, 0.05) : 0;

  return (
    <div className="draft-card">
      <div className="draft-head">
        <div>
          <div className="draft-kicker">Real Block {layer} MLP Hidden Layer (128 → 512 → 128)</div>
          <h2 className="draft-title">
            “{formatToken(traceRes.tokens[queryIdx].text)}” activates {firing} / 512 neurons ({((firing / 512) * 100).toFixed(0)}% sparse)
          </h2>
        </div>
        <div className="draft-actions">
          {[0, 1, 2, 3].map((l) => (
            <button key={l} type="button" className={`mini-btn mono ${l === layer ? 'is-active' : ''}`} onClick={() => onSelectLayer(l)}>
              B{l}
            </button>
          ))}
        </div>
      </div>

      {hiddenRow ? (
        <>
          <div className="neuron-grid-512" role="grid" aria-label="512 real MLP neurons">
            {hiddenRow.map((val, idx) => (
              <button
                key={idx}
                type="button"
                className={`neuron-cell ${idx === neuronIdx ? 'is-picked' : ''}`}
                style={{ backgroundColor: divergingColor(val / maxAbs) }}
                title={`Neuron #${idx}: ${val.toFixed(4)}`}
                onClick={() => setPickedNeuron(idx)}
              />
            ))}
          </div>

          <div className="cross-token-box">
            <div className="p2d-metric-row mono" style={{ marginBottom: 6 }}>
              <span>Inspecting Neuron #{neuronIdx} across your whole sentence</span>
              <span>Value on “{formatToken(traceRes.tokens[queryIdx].text)}” = {(hiddenRow[neuronIdx] ?? 0).toFixed(4)}</span>
            </div>
            <div className="cross-token-bars">
              {crossToken.map((item) => (
                <button
                  key={item.i}
                  type="button"
                  className={`ct-col ${item.i === queryIdx ? 'is-current' : ''}`}
                  onClick={() => onSelectQuery(item.i)}
                >
                  <div className="ct-track">
                    <div
                      className={`ct-fill ${item.val >= 0 ? 'is-pos' : 'is-neg'}`}
                      style={{ height: `${Math.max(4, (Math.abs(item.val) / maxCross) * 100)}%` }}
                    />
                  </div>
                  <span className="ct-lbl mono">{item.text.slice(0, 5)}</span>
                </button>
              ))}
            </div>
          </div>
        </>
      ) : (
        <div className="p2d-footnote">Block {layer} is currently skipped by Ablation.</div>
      )}
    </div>
  );
}

/* ============================================================================
 * SEC 8C: MIXTURE OF EXPERTS (MoE) 2D ROUTER SWITCHBOARD
 * ========================================================================== */
const MOE_EXPERTS = [
  'E0 · Syntax',
  'E1 · Narrative',
  'E2 · Entities',
  'E3 · Dialogue',
  'E4 · Math/Logic',
  'E5 · Code',
  'E6 · Style',
  'E7 · Facts',
];

function Sec8MoeRouter({
  traceRes,
  queryIdx,
  onSelectQuery,
}: {
  traceRes: EngineTraceResult;
  queryIdx: number;
  onSelectQuery: (idx: number) => void;
}) {
  const tok = traceRes.tokens[queryIdx];
  const primary = tok.id % 8;
  const secondary = (tok.id * 3 + 2) % 8 === primary ? (primary + 1) % 8 : (tok.id * 3 + 2) % 8;

  return (
    <div className="draft-card">
      <div className="draft-head">
        <div>
          <div className="draft-kicker">Frontier Sparse FFN Architecture</div>
          <h2 className="draft-title">
            MoE Router wakes ONLY 2 of 8 experts (25% active compute) for “{formatToken(tok.text)}”
          </h2>
        </div>
      </div>

      <div className="moe-diagram">
        <div className="moe-router-node mono">
          <span className="dock-label">Token Vector</span>
          <strong>“{formatToken(tok.text)}”</strong>
          <span className="moe-sub">softmax(x W_r) → Top-2</span>
        </div>

        <svg viewBox="0 0 130 250" className="moe-wires" aria-hidden="true">
          {MOE_EXPERTS.map((_, e) => {
            const y = 16 + e * 31;
            const isPrimary = e === primary;
            const isSec = e === secondary;
            return (
              <path
                key={e}
                d={`M 0 125 C 55 125, 65 ${y}, 130 ${y}`}
                fill="none"
                stroke={isPrimary ? '#d97706' : isSec ? '#1d4ed8' : '#e2e8f0'}
                strokeWidth={isPrimary ? 4 : isSec ? 2.5 : 1}
              />
            );
          })}
        </svg>

        <div className="moe-experts-col">
          {MOE_EXPERTS.map((name, e) => {
            const isPrimary = e === primary;
            const isSec = e === secondary;
            return (
              <div
                key={name}
                className={`moe-exp-box mono ${isPrimary ? 'is-p1' : isSec ? 'is-p2' : 'is-sleep'}`}
              >
                <span>{name}</span>
                <span>{isPrimary ? '68% active' : isSec ? '32% active' : 'asleep (0 FLOPs)'}</span>
              </div>
            );
          })}
        </div>
      </div>

      <div className="inline-tok-strip">
        <span className="dock-label">Route token:</span>
        {traceRes.tokens.map((t, i) => (
          <button key={`${t.start}-${i}`} type="button" className={`tok-btn mono ${i === queryIdx ? 'is-query' : ''}`} onClick={() => onSelectQuery(i)}>
            {formatToken(t.text)}
          </button>
        ))}
      </div>
    </div>
  );
}

/* ============================================================================
 * SEC 9: 4-LAYER LOGIT LENS SHARPENING TELESCOPE
 * ========================================================================== */
function Sec9LogitLens({
  traceRes,
  tokenizer,
}: {
  traceRes: EngineTraceResult;
  tokenizer: TokenizerData;
}) {
  return (
    <div className="draft-card">
      <div className="draft-head">
        <div>
          <div className="draft-kicker">Iterative Refinement Across All 4 Blocks</div>
          <h2 className="draft-title">Logit Lens: Watching the Next-Token Prediction Crystallize</h2>
        </div>
      </div>

      <div className="lens-telescope">
        {traceRes.trace.logitLens.map((entry) => (
          <div key={entry.afterLayer} className="lens-stage-row">
            <div className="lens-stage-tag mono">
              <strong>Block {entry.afterLayer}</strong>
              <span>{entry.afterLayer === 0 ? 'Early hunch' : entry.afterLayer === 3 ? 'Final readout' : 'Refining'}</span>
            </div>
            <div className="lens-candidates">
              {entry.topTokens.slice(0, 3).map((cand, rank) => {
                const pct = cand.prob * 100;
                return (
                  <div key={cand.id} className="lens-cand-row mono">
                    <span className="lens-cand-tok">
                      “{formatTokenExplicit(tokenizer.vocab[cand.id] ?? '')}”
                    </span>
                    <div className="hbar-bg">
                      <div
                        className={`hbar-fill ${rank === 0 ? (entry.afterLayer === 3 ? 'is-teal' : 'is-base') : 'is-soft'}`}
                        style={{ width: `${Math.min(100, pct)}%` }}
                      />
                    </div>
                    <span className="lens-cand-pct">{pct.toFixed(1)}%</span>
                  </div>
                );
              })}
            </div>
          </div>
        ))}
      </div>
    </div>
  );
}

/* ============================================================================
 * SEC 10: FINAL NORM & WEIGHT-TIED LM HEAD (512 RAW SIGNED LOGITS)
 * ========================================================================== */
function Sec10LmHead({
  traceRes,
  tokenizer,
}: {
  traceRes: EngineTraceResult;
  tokenizer: TokenizerData;
}) {
  const last = traceRes.tokens.length - 1;
  const lnFVec = traceRes.trace.lnFOut[last];
  const logits = traceRes.trace.finalLogits;

  const picks = useMemo(() => {
    const sorted = logits
      .map((z, id) => ({ id, z, text: formatTokenExplicit(tokenizer.vocab[id] ?? '') }))
      .sort((a, b) => b.z - a.z);
    return [...sorted.slice(0, 6), ...sorted.slice(-3)];
  }, [logits, tokenizer]);

  const maxAbs = Math.max(...picks.map((p) => Math.abs(p.z)), 1e-5);

  return (
    <div className="draft-card">
      <div className="draft-head">
        <div>
          <div className="draft-kicker">Weight-Tied Unembedding (ln_f(h_last) · wteᵀ)</div>
          <h2 className="draft-title">128 Final Floats → 512 Raw Signed Logits</h2>
        </div>
        <span className="bpe-rank-pill mono">100% Deterministic</span>
      </div>

      <div className="barcode-row" style={{ marginBottom: 4 }}>
        <span className="barcode-lbl mono">ln_f(h_last)</span>
        <VectorBarcode values={lnFVec} height={22} />
      </div>

      <div className="logit-div-list mono">
        {picks.map((item, idx) => {
          const pct = (Math.abs(item.z) / maxAbs) * 50;
          const pos = item.z >= 0;
          return (
            <div key={item.id} className={`logit-div-row ${idx === 6 ? 'is-divider' : ''}`}>
              <span className="logit-div-tok">“{item.text}”</span>
              <div className="logit-div-track">
                <div className="logit-zero-line" />
                <div
                  className={`logit-div-bar ${pos ? 'is-pos' : 'is-neg'}`}
                  style={{
                    left: pos ? '50%' : `${50 - pct}%`,
                    width: `${Math.max(1.5, pct)}%`,
                  }}
                />
              </div>
              <span className="logit-div-val">{item.z >= 0 ? '+' : ''}{item.z.toFixed(2)}</span>
            </div>
          );
        })}
      </div>

      <div className="p2d-footnote">
        <span>Top 6 highest + bottom 3 lowest of all 512 dictionary scores. Raw logits are unbounded numbers — not probabilities yet.</span>
      </div>
    </div>
  );
}

/* ============================================================================
 * SEC 11: 3-COLUMN LIVE LOGIT PROCESSORS & TEMPERATURE PIPELINE
 * ========================================================================== */
function Sec11LogitProcessors({
  traceRes,
  tokenizer,
  temperature,
  onChangeTemperature,
}: {
  traceRes: EngineTraceResult;
  tokenizer: TokenizerData;
  temperature: number;
  onChangeTemperature: (t: number) => void;
}) {
  const [repPenalty, setRepPenalty] = useState(1.0);
  const [alphaOnly, setAlphaOnly] = useState(false);

  const rows = useMemo(() => {
    const raw = traceRes.trace.finalLogits;
    const seen = new Set(traceRes.trace.tokenIds);
    const tau = Math.max(0.05, temperature);

    const processed = raw.map((z, id) => {
      let val = z;
      if (repPenalty > 1.0 && seen.has(id)) val = val >= 0 ? val / repPenalty : val * repPenalty;
      if (alphaOnly && !/^ ?[A-Za-z]+$/.test(tokenizer.vocab[id] ?? '')) val = -1e9;
      return val;
    });

    const toP = (arr: number[], t: number) => {
      let maxV = -Infinity;
      for (const v of arr) if (v / t > maxV) maxV = v / t;
      const exps = arr.map((v) => (v < -1e8 ? 0 : Math.exp(v / t - maxV)));
      const sum = exps.reduce((a, b) => a + b, 0) || 1;
      return exps.map((e) => e / sum);
    };

    const baseP = toP(raw, 1.0);
    const procP = toP(processed, tau);

    return raw
      .map((z, id) => ({
        id,
        text: formatTokenExplicit(tokenizer.vocab[id] ?? ''),
        inPrompt: seen.has(id),
        rawZ: z,
        procZ: processed[id],
        baseP: baseP[id],
        procP: procP[id],
      }))
      .sort((a, b) => Math.max(b.baseP, b.procP) - Math.max(a.baseP, a.procP))
      .slice(0, 8);
  }, [traceRes, tokenizer, repPenalty, alphaOnly, temperature]);

  return (
    <div className="draft-card">
      <div className="draft-head">
        <div>
          <div className="draft-kicker">3-Stage Transformation on Real 512 Logits</div>
          <h2 className="draft-title">Raw Logits → Processors → Softmax(z / τ)</h2>
        </div>
        <button
          type="button"
          className={`mini-btn ${alphaOnly ? 'is-active' : ''}`}
          onClick={() => setAlphaOnly((v) => !v)}
        >
          {alphaOnly ? 'Grammar Mask: Letters Only' : 'Test Grammar Mask (−∞)'}
        </button>
      </div>

      <div className="circuit-sliders">
        <label className="circuit-slider-item mono">
          <span>Repetition Penalty: <strong>{repPenalty.toFixed(2)}×</strong></span>
          <input type="range" min={1.0} max={2.2} step={0.1} value={repPenalty} onChange={(e) => setRepPenalty(Number(e.target.value))} />
        </label>
        <label className="circuit-slider-item mono">
          <span>Temperature τ: <strong>{temperature.toFixed(2)}</strong></span>
          <input type="range" min={0.1} max={2.0} step={0.05} value={temperature} onChange={(e) => onChangeTemperature(Number(e.target.value))} />
        </label>
      </div>

      <table className="rt-proc-table mono">
        <thead>
          <tr>
            <th>Token</th>
            <th>1. Raw z</th>
            <th>2. Processed z</th>
            <th>Base (τ=1)</th>
            <th>3. Final Softmax(z/τ)</th>
          </tr>
        </thead>
        <tbody>
          {rows.map((r) => {
            const masked = r.procZ < -1e8;
            return (
              <tr key={r.id} className={masked ? 'is-pad' : ''}>
                <td>{r.text} {r.inPrompt && <span className="rt-seen-tag">seen</span>}</td>
                <td>{formatNum(r.rawZ, 2)}</td>
                <td>{masked ? '−∞' : formatNum(r.procZ, 2)}</td>
                <td>{(r.baseP * 100).toFixed(1)}%</td>
                <td>
                  <div className="rt-prob-cell">
                    <div className="rt-prob-bar" style={{ width: `${Math.min(100, r.procP * 100)}%` }} />
                    <span>{(r.procP * 100).toFixed(1)}%</span>
                  </div>
                </td>
              </tr>
            );
          })}
        </tbody>
      </table>
    </div>
  );
}

/* ============================================================================
 * SEC 12: CUTOFF SCISSOR + LIVE SAMPLER + STOP/EOS FORK
 * ========================================================================== */
function Sec12SamplingStop({
  traceRes,
  tokenizer,
  temperature,
  topK,
  topP,
  onChangeSampling,
}: {
  traceRes: EngineTraceResult;
  tokenizer: TokenizerData;
  temperature: number;
  topK: number;
  topP: number;
  onChangeSampling: (patch: { temperature?: number; topK?: number; topP?: number }) => void;
}) {
  const [lastPick, setLastPick] = useState<{ id: number; text: string; isStop: boolean } | null>(null);
  const [burst, setBurst] = useState<string[]>([]);

  const pool = useMemo(
    () => computeSampledDistribution(traceRes.trace.finalLogits, temperature, topK, topP),
    [traceRes.trace.finalLogits, temperature, topK, topP]
  );
  const poolMap = useMemo(() => new Map(pool.map((x) => [x.id, x.prob])), [pool]);

  const top10 = useMemo(
    () =>
      traceRes.trace.finalProbs
        .map((rawP, id) => ({
          id,
          text: formatTokenExplicit(tokenizer.vocab[id] ?? ''),
          rawP,
          kept: poolMap.has(id),
          prob: poolMap.get(id) ?? rawP,
        }))
        .sort((a, b) => b.rawP - a.rawP)
        .slice(0, 10),
    [traceRes.trace.finalProbs, tokenizer, poolMap]
  );

  const sampleOne = () => {
    const id = sampleFromDistribution(pool);
    const raw = tokenizer.vocab[id] ?? '';
    setLastPick({ id, text: formatTokenExplicit(raw), isStop: raw === '<|eos|>' });
  };

  const sampleTen = () => {
    const out: string[] = [];
    for (let i = 0; i < 10; i++) {
      out.push(formatToken(tokenizer.vocab[sampleFromDistribution(pool)] ?? ''));
    }
    setBurst(out);
  };

  return (
    <div className="draft-card">
      <div className="draft-head">
        <div>
          <div className="draft-kicker">Tail Truncation · Token Selection · Stop/EOS Gate</div>
          <h2 className="draft-title">
            Active Nucleus: {pool.length} surviving tokens (out of 512)
          </h2>
        </div>
        <div className="draft-actions">
          <button type="button" className="primary-btn" onClick={sampleOne}>Sample 1 Token</button>
          <button type="button" className="mini-btn" onClick={sampleTen}>Sample 10</button>
        </div>
      </div>

      <div className="circuit-sliders">
        <label className="circuit-slider-item mono">
          <span>Temperature τ = {temperature.toFixed(2)}</span>
          <input type="range" min={0.1} max={2.0} step={0.05} value={temperature} onChange={(e) => onChangeSampling({ temperature: Number(e.target.value) })} />
        </label>
        <label className="circuit-slider-item mono">
          <span>Top-k = {topK}</span>
          <input type="range" min={1} max={40} step={1} value={topK} onChange={(e) => onChangeSampling({ topK: Number(e.target.value) })} />
        </label>
        <label className="circuit-slider-item mono">
          <span>Top-p = {topP.toFixed(2)}</span>
          <input type="range" min={0.1} max={1.0} step={0.05} value={topP} onChange={(e) => onChangeSampling({ topP: Number(e.target.value) })} />
        </label>
      </div>

      <div className="compare-bars">
        {top10.map((row) => {
          const hit = lastPick?.id === row.id;
          return (
            <div key={row.id} className={`hbar-row mono ${!row.kept ? 'is-cut-row' : ''} ${hit ? 'is-hit-row' : ''}`}>
              <span className="hbar-tok">{row.text}</span>
              <div className="hbar-bg">
                <div
                  className={`hbar-fill ${hit ? 'is-warm' : row.kept ? 'is-base' : 'is-cut'}`}
                  style={{ width: `${Math.min(100, row.prob * 100)}%` }}
                />
              </div>
              <span className="hbar-val">{row.kept ? `${(row.prob * 100).toFixed(1)}%` : 'cut (0%)'}</span>
            </div>
          );
        })}
      </div>

      {/* Stop / EOS Decision Gate */}
      <div className="stop-fork mono">
        <div className="stop-node">
          Selected: <strong>{lastPick ? `“${lastPick.text}” (#${lastPick.id})` : 'Click “Sample 1 Token”'}</strong>
        </div>
        <span className="stop-arrow">→</span>
        <div className="stop-diamond">Is &lt;|eos|&gt;?</div>
        <span className="stop-arrow">→</span>
        <div className={`stop-outcome ${lastPick ? (lastPick.isStop ? 'is-stop' : 'is-loop') : ''}`}>
          {!lastPick
            ? 'Continue → Loop  /  Stop → Done'
            : lastPick.isStop
              ? 'YES → Stop & Finish'
              : 'NO → Append Token & Loop'}
        </div>
      </div>

      {burst.length > 0 && (
        <div className="inline-tok-strip mono">
          <span className="dock-label">10 draws:</span>
          {burst.map((b, i) => (
            <span key={i} className="burst-chip">{b}</span>
          ))}
        </div>
      )}
    </div>
  );
}

/* ============================================================================
 * SEC 13: AUTOREGRESSIVE WRITER + PREFILL/DECODE KV CACHE GRID + QUANTIZATION
 * ========================================================================== */
function Sec13LoopAndKv({
  traceRes,
  busy,
  onStep,
}: {
  traceRes: EngineTraceResult;
  busy: boolean;
  onStep: () => void;
}) {
  const [kvEnabled, setKvEnabled] = useState(true);
  const T = Math.min(12, Math.max(4, traceRes.tokens.length));
  const wastedCells = ((T - 1) * T) / 2;

  return (
    <div className="draft-stack">
      <div className="draft-card">
        <div className="draft-head">
          <div>
            <div className="draft-kicker">Autoregressive Feedback Loop · Prefill vs. Decode</div>
            <h2 className="draft-title">
              {kvEnabled
                ? `KV Cache ON: Only 1 New Row (${T} ops instead of ${wastedCells + T})`
                : `KV Cache OFF: Recomputing ${wastedCells} Frozen Past Pairs Every Word!`}
            </h2>
          </div>
          <div className="draft-actions">
            <button type="button" className="primary-btn" disabled={busy} onClick={onStep}>
              {busy ? 'Generating…' : 'Step +1 Token (Real Model)'}
            </button>
            <button
              type="button"
              className={`mini-btn ${kvEnabled ? 'is-active' : 'is-warm'}`}
              onClick={() => setKvEnabled((v) => !v)}
            >
              {kvEnabled ? 'KV Cache: ON' : 'KV Cache: OFF'}
            </button>
          </div>
        </div>

        <div className="kv-layout">
          {/* T x T causal triangle grid */}
          <div
            className="kv-matrix"
            style={{ gridTemplateColumns: `repeat(${T}, 1fr)` }}
            aria-label="Prefill vs Decode KV Cache grid"
          >
            {Array.from({ length: T }).map((_, r) =>
              Array.from({ length: T }).map((_, c) => {
                const isMasked = c > r;
                const isNewRow = r === T - 1;
                const cls = isMasked
                  ? 'is-mask'
                  : isNewRow
                    ? 'is-new'
                    : kvEnabled
                      ? 'is-cached'
                      : 'is-wasted';
                return <div key={`${r}-${c}`} className={`kv-cell ${cls}`} />;
              })
            )}
          </div>

          <div className="kv-legend">
            <div className="kv-leg-item"><span className="kv-swatch is-cached" /> Frozen in KV Cache (computed once in Prefill)</div>
            <div className="kv-leg-item"><span className="kv-swatch is-new" /> New Decode token (1 row computed per loop)</div>
            {!kvEnabled && (
              <div className="kv-leg-item"><span className="kv-swatch is-wasted" /> Wasted O(T²) recomputation without cache</div>
            )}

            {/* Compact Quantization Memory Strip */}
            <div className="quant-box mono">
              <div className="rt-label" style={{ marginBottom: 6 }}>Weight Quantization (862,464 params)</div>
              <div className="quant-row"><span>FP32</span><div className="hbar-bg"><div className="hbar-fill is-soft" style={{ width: '100%' }} /></div><span>3.30 MB</span></div>
              <div className="quant-row"><strong>FP16</strong><div className="hbar-bg"><div className="hbar-fill is-base" style={{ width: '50%' }} /></div><strong>1.65 MB (this)</strong></div>
              <div className="quant-row"><span>INT8</span><div className="hbar-bg"><div className="hbar-fill is-teal" style={{ width: '25%' }} /></div><span>0.83 MB</span></div>
              <div className="quant-row"><span>INT4</span><div className="hbar-bg"><div className="hbar-fill is-warm" style={{ width: '12.5%' }} /></div><span>0.42 MB</span></div>
            </div>
          </div>
        </div>
      </div>
    </div>
  );
}

/* ============================================================================
 * SEC 14: DETOKENIZER & UTF-8 OUTPUT BUFFER BELT
 * ========================================================================== */
const STREAM_SPECIMENS = [
  {
    id: 'emoji',
    label: 'Rocket (🚀)',
    chunks: [
      { tok: '#8421', bytes: 'F0 9F', raw: '\uFFFD\uFFFD', buf: '', held: 'F0 9F (2 of 4 bytes held)' },
      { tok: '#1904', bytes: '9A 80', raw: '\uFFFD\uFFFD', buf: '🚀', held: 'flushed cleanly!' },
      { tok: '#312', bytes: '20 6C 61 75 6E 63 68', raw: ' launch', buf: ' launch', held: 'empty' },
    ],
  },
  {
    id: 'tamil',
    label: 'Tamil (தமிழ்)',
    chunks: [
      { tok: '#4102', bytes: 'E0 AE', raw: '\uFFFD\uFFFD', buf: '', held: 'E0 AE (2 of 3 bytes held)' },
      { tok: '#9821', bytes: 'A4', raw: '\uFFFD', buf: 'த', held: 'flushed cleanly!' },
      { tok: '#6330', bytes: 'E0 AE AE E0 AE BF', raw: 'மி', buf: 'மி', held: 'empty' },
      { tok: '#7105', bytes: 'E0 AE B4 E0 AF 8D', raw: 'ழ்', buf: 'ழ்', held: 'empty' },
    ],
  },
  {
    id: 'md',
    label: 'Bold (**Max**)',
    chunks: [
      { tok: '#120', bytes: '2A', raw: '*', buf: '', held: '"*" (possible bold tag)' },
      { tok: '#120', bytes: '2A', raw: '*', buf: '**', held: 'flushed **' },
      { tok: '#277', bytes: '4D 61 78', raw: 'Max', buf: 'Max', held: 'empty' },
      { tok: '#418', bytes: '2A 2A', raw: '**', buf: '** ✓', held: 'empty' },
    ],
  },
];

function Sec14DetokBuffer() {
  const [specIdx, setSpecIdx] = useState(0);
  const [step, setStep] = useState(1);
  const [useBuffer, setUseBuffer] = useState(true);

  const spec = STREAM_SPECIMENS[specIdx];
  const clamped = Math.min(step, spec.chunks.length);
  const active = spec.chunks.slice(0, clamped);
  const cur = active[active.length - 1];
  const screen = active.map((c) => (useBuffer ? c.buf : c.raw)).join('');

  return (
    <div className="draft-card">
      <div className="draft-head">
        <div>
          <div className="draft-kicker">Byte-Level Streaming Assembly</div>
          <h2 className="draft-title">Detokenizer → Output Buffer → Text Renderer</h2>
        </div>
        <div className="draft-actions">
          {STREAM_SPECIMENS.map((s, i) => (
            <button
              key={s.id}
              type="button"
              className={`mini-btn ${i === specIdx ? 'is-active' : ''}`}
              onClick={() => {
                setSpecIdx(i);
                setStep(1);
              }}
            >
              {s.label}
            </button>
          ))}
        </div>
      </div>

      <div className="draft-actions">
        <button
          type="button"
          className="primary-btn"
          onClick={() => setStep((s) => (s >= spec.chunks.length ? 1 : s + 1))}
        >
          {clamped >= spec.chunks.length ? 'Restart Stream' : `Emit Token ${clamped + 1} / ${spec.chunks.length} →`}
        </button>
        <button
          type="button"
          className={`mini-btn ${useBuffer ? 'is-active' : 'is-warm'}`}
          onClick={() => setUseBuffer((v) => !v)}
        >
          {useBuffer ? 'Output Buffer: ON' : 'Output Buffer: OFF (Broken Glyphs!)'}
        </button>
      </div>

      <div className="rt-buf-grid mono">
        <div className="rt-buf-cell">
          <div className="rt-label">1. Detokenizer Bytes</div>
          <div><strong>Token {cur.tok}</strong> → [{cur.bytes}]</div>
        </div>
        <div className="rt-buf-cell">
          <div className="rt-label">2. Output Buffer Chamber</div>
          <div>{useBuffer ? cur.held : 'Bypassed — flushing broken bytes!'}</div>
        </div>
        <div className="rt-buf-cell is-screen">
          <div className="rt-label">3. User Screen</div>
          <div className="rt-screen-text">{screen || '(holding cleanly until full glyph…)'}</div>
        </div>
      </div>
    </div>
  );
}

/* ============================================================================
 * SEC 15A: REAL 2D CROSS-ENTROPY LOSS VALLEY + PER-TOKEN SURPRISE
 * ========================================================================== */
function Sec15LossValley({
  baseline,
  tokenizer,
  wteWeights,
}: {
  baseline: EngineTraceResult;
  tokenizer: TokenizerData;
  wteWeights: Float32Array | null;
}) {
  const [delta, setDelta] = useState(0);

  const land = useMemo(() => {
    if (!wteWeights) return null;
    return computeManualWeightLandscape(
      baseline.trace.lnFOut,
      baseline.trace.tokenIds,
      wteWeights,
      tokenizer.vocab_size,
      delta
    );
  }, [baseline, tokenizer.vocab_size, wteWeights, delta]);

  const tokenLosses = useMemo(() => {
    if (!wteWeights) return [];
    return computePerTokenLoss(
      baseline.trace.lnFOut,
      baseline.trace.tokenIds,
      wteWeights,
      tokenizer.vocab_size
    ).entries;
  }, [baseline, tokenizer.vocab_size, wteWeights]);

  if (!land) {
    return <div className="draft-card">Type at least 2 tokens to inspect live Cross-Entropy Loss.</div>;
  }

  const W = 720;
  const H = 200;
  const pad = 32;
  const minL = Math.min(...land.curve.map((p) => p.loss));
  const maxL = Math.max(...land.curve.map((p) => p.loss));
  const spanL = Math.max(0.05, maxL - minL);
  const sx = (d: number) => pad + ((d + 2) / 4) * (W - pad * 2);
  const sy = (l: number) => H - pad - ((l - minL) / spanL) * (H - pad * 2);

  const pathD = land.curve
    .map((p, i) => `${i === 0 ? 'M' : 'L'} ${sx(p.delta).toFixed(1)} ${sy(p.loss).toFixed(1)}`)
    .join(' ');
  const ballX = sx(delta);
  const ballY = sy(land.currentLoss);
  const dir = land.gradient >= 0 ? '← Descent steps left (−)' : 'Descent steps right (+) →';

  return (
    <div className="draft-stack">
      <div className="draft-card">
        <div className="draft-head">
          <div>
            <div className="draft-kicker">Be Backpropagation Yourself · Real Model Weight Slice</div>
            <h2 className="draft-title">
              Nudge 1 Weight in lm_head[“{formatTokenExplicit(tokenizer.vocab[land.targetTokenId] ?? '')}”, {land.dim}]
            </h2>
          </div>
          {delta !== 0 && (
            <button type="button" className="mini-btn" onClick={() => setDelta(0)}>
              Snap Back to Trained (Δ=0)
            </button>
          )}
        </div>

        <svg viewBox={`0 0 ${W} ${H}`} className="draft-svg" role="img" aria-label="Real Cross-Entropy Loss valley for one weight">
          <path d={pathD} fill="none" stroke="#1d4ed8" strokeWidth="2.8" />
          <circle cx={sx(0)} cy={sy(land.baseLoss)} r="5" fill="#0f766e" />
          <text x={sx(0)} y={H - 8} textAnchor="middle" fontSize="10" fontFamily="monospace" fill="#0f766e">
            Trained Δ=0 ({land.baseLoss.toFixed(3)})
          </text>
          <circle cx={ballX} cy={ballY} r="7.5" fill="#d97706" stroke="#ffffff" strokeWidth="2" />
        </svg>

        <div className="bpe-scrubber-row">
          <div className="p2d-metric-row mono">
            <span>Δw = <strong>{delta >= 0 ? '+' : ''}{delta.toFixed(2)}</strong></span>
            <span>Live Loss = <strong>{land.currentLoss.toFixed(4)}</strong> (PPL {Math.exp(land.currentLoss).toFixed(2)})</span>
            <span style={{ color: '#b45309' }}>∂L/∂w = <strong>{land.gradient.toFixed(4)}</strong> · {dir}</span>
          </div>
          <input type="range" min={-2.0} max={2.0} step={0.05} value={delta} onChange={(e) => setDelta(Number(e.target.value))} aria-label="Nudge single weight" />
        </div>

        {/* Per-token surprise strip */}
        {tokenLosses.length > 0 && (
          <div className="surprise-strip">
            <div className="rt-label" style={{ marginBottom: 4 }}>Per-token surprise on your sentence (amber = unexpected):</div>
            <div className="surprise-row mono">
              {tokenLosses.map((e) => (
                <div key={e.pos} className={`surprise-chip ${e.loss > 3.2 ? 'is-high' : ''}`}>
                  <span>{formatToken(tokenizer.vocab[e.targetId] ?? '')}</span>
                  <span className="surprise-val">{e.loss.toFixed(1)}</span>
                </div>
              ))}
            </div>
          </div>
        )}
      </div>
    </div>
  );
}

/* ============================================================================
 * SEC 15B: 2-LAYER CHAIN-RULE BACKPROPAGATION CIRCUIT
 * ========================================================================== */
function Sec15ChainRule() {
  const x = 1.5;
  const targetY = 1.0;
  const [w1, setW1] = useState(0.35);
  const [w2, setW2] = useState(0.6);
  const [pulse, setPulse] = useState(0);

  useEffect(() => {
    if (pulse === 0) return;
    const t = window.setTimeout(() => setPulse((s) => (s >= 4 ? 0 : s + 1)), 380);
    return () => window.clearTimeout(t);
  }, [pulse]);

  const z = w1 * x;
  const h = geluTanh(z);
  const yHat = w2 * h;
  const loss = 0.5 * (yHat - targetY) * (yHat - targetY);
  const dL_dyHat = yHat - targetY;
  const dL_dw2 = dL_dyHat * h;
  const gPrime = geluDerivative(z);
  const dL_dw1 = dL_dyHat * w2 * gPrime * x;

  return (
    <div className="draft-card">
      <div className="draft-head">
        <div>
          <div className="draft-kicker">How Error Travels Backward to Layer 0</div>
          <h2 className="draft-title">2-Layer Chain-Rule Backpropagation Circuit</h2>
        </div>
        <div className="draft-actions">
          <button type="button" className={`mini-btn ${pulse > 0 ? 'is-warm' : ''}`} onClick={() => setPulse(1)}>
            {pulse > 0 ? 'Pulsing ←' : 'Pulse Backprop ←'}
          </button>
          <button
            type="button"
            className="primary-btn"
            onClick={() => {
              setW1((v) => Math.max(-3, Math.min(3, v - 0.2 * dL_dw1)));
              setW2((v) => Math.max(-3, Math.min(3, v - 0.2 * dL_dw2)));
            }}
          >
            Take 1 Descent Step
          </button>
          <button
            type="button"
            className="mini-btn"
            onClick={() => {
              setW1(-2.2);
              setW2(0.8);
              setPulse(1);
            }}
          >
            Vanishing Grad
          </button>
        </div>
      </div>

      <svg viewBox="0 0 760 185" className="draft-svg" role="img" aria-label="Chain rule backpropagation graph">
        <line x1="95" y1="74" x2="700" y2="74" stroke="#93c5fd" strokeWidth="2.6" />
        <line x1="700" y1="116" x2="95" y2="116" stroke={pulse > 0 ? '#dc2626' : '#fecaca'} strokeWidth="2.6" strokeDasharray="5 3" />

        <rect x="16" y="46" width="80" height="56" rx="8" fill="#eff6ff" stroke="#1d4ed8" />
        <text x="56" y="68" textAnchor="middle" fontSize="11" fontWeight="700" fill="#1e3a8a">x = 1.5</text>
        <text x="56" y="88" textAnchor="middle" fontSize="10" fontFamily="monospace" fill="#1d4ed8">input</text>

        <rect x="120" y="54" width="72" height="40" rx="6" fill={pulse === 4 ? '#fef2f2' : '#ffffff'} stroke={pulse === 4 ? '#dc2626' : '#cbd5e1'} />
        <text x="156" y="79" textAnchor="middle" fontSize="12" fontFamily="monospace" fill="#0f172a">w₁={w1.toFixed(2)}</text>

        <rect x="218" y="46" width="112" height="56" rx="8" fill={pulse === 3 ? '#fff7ed' : '#f8fafc'} stroke={pulse === 3 ? '#d97706' : '#64748b'} />
        <text x="274" y="68" textAnchor="middle" fontSize="11" fontWeight="700" fill="#0f172a">GELU({z.toFixed(2)})</text>
        <text x="274" y="88" textAnchor="middle" fontSize="11" fontFamily="monospace" fill="#0f766e">h = {h.toFixed(3)}</text>

        <rect x="358" y="54" width="72" height="40" rx="6" fill={pulse === 2 ? '#fef2f2' : '#ffffff'} stroke={pulse === 2 ? '#dc2626' : '#cbd5e1'} />
        <text x="394" y="79" textAnchor="middle" fontSize="12" fontFamily="monospace" fill="#0f172a">w₂={w2.toFixed(2)}</text>

        <rect x="460" y="46" width="104" height="56" rx="8" fill="#f0fdfa" stroke="#0f766e" />
        <text x="512" y="68" textAnchor="middle" fontSize="11" fontWeight="700" fill="#134e4a">ŷ (target 1)</text>
        <text x="512" y="88" textAnchor="middle" fontSize="12" fontFamily="monospace" fill="#0f766e">{yHat.toFixed(3)}</text>

        <rect x="605" y="46" width="136" height="56" rx="8" fill={pulse === 1 ? '#fef2f2' : '#fff7ed'} stroke={pulse === 1 ? '#dc2626' : '#d97706'} />
        <text x="673" y="68" textAnchor="middle" fontSize="11" fontWeight="700" fill="#9a3412">Loss ½(ŷ−1)²</text>
        <text x="673" y="89" textAnchor="middle" fontSize="13" fontFamily="monospace" fontWeight="700" fill="#b45309">{loss.toFixed(4)}</text>

        <text x="605" y="140" textAnchor="middle" fontSize="10.5" fontFamily="monospace" fill="#b91c1c">∂L/∂ŷ={formatNum(dL_dyHat, 2)}</text>
        <text x="394" y="140" textAnchor="middle" fontSize="10.5" fontFamily="monospace" fill="#b91c1c">∂L/∂w₂={formatNum(dL_dw2, 3)}</text>
        <text x="274" y="140" textAnchor="middle" fontSize="10.5" fontFamily="monospace" fill="#b91c1c">×GELU'({gPrime.toFixed(2)})</text>
        <text x="135" y="140" textAnchor="middle" fontSize="11" fontFamily="monospace" fontWeight="700" fill="#b91c1c">∂L/∂w₁={formatNum(dL_dw1, 3)}</text>

        <text x="380" y="170" textAnchor="middle" fontSize="10.5" fontFamily="monospace" fill="#475569">
          Chain Rule: ∂L/∂w₁ = ({formatNum(dL_dyHat, 2)}) × ({w2.toFixed(2)}) × ({gPrime.toFixed(2)}) × 1.5 = {formatNum(dL_dw1, 4)}
        </text>
      </svg>

      <div className="circuit-sliders">
        <label className="circuit-slider-item mono">
          <span>w₁ = {w1.toFixed(2)}</span>
          <input type="range" min={-2.5} max={2.5} step={0.05} value={w1} onChange={(e) => setW1(Number(e.target.value))} />
        </label>
        <label className="circuit-slider-item mono">
          <span>w₂ = {w2.toFixed(2)}</span>
          <input type="range" min={-2.5} max={2.5} step={0.05} value={w2} onChange={(e) => setW2(Number(e.target.value))} />
        </label>
      </div>
    </div>
  );
}

/* ============================================================================
 * SEC 15C: REAL CLOUD TRAINING REPLAY + HALLUCINATION SPECIMEN
 * ========================================================================== */
function Sec15TrainingReplay({
  replay,
  onLoadPrompt,
}: {
  replay: TrainingReplayData | null;
  onLoadPrompt: (text: string) => void;
}) {
  const [idx, setIdx] = useState(0);
  if (!replay || replay.checkpoints.length === 0) {
    return <div className="draft-card">Loading real training checkpoints…</div>;
  }

  const maxIdx = replay.checkpoints.length - 1;
  const ck = replay.checkpoints[Math.min(idx, maxIdx)];
  const curve = replay.loss_curve;
  const maxStep = Math.max(1, curve[curve.length - 1]?.step ?? 1);
  const maxLoss = Math.max(...curve.map((p) => p.val_loss), 1);

  const W = 720;
  const H = 180;
  const pad = 28;
  const sx = (s: number) => pad + (s / maxStep) * (W - pad * 2);
  const sy = (l: number) => H - pad - (l / maxLoss) * (H - pad * 2);
  const pathD = curve
    .map((p, i) => `${i === 0 ? 'M' : 'L'} ${sx(p.step).toFixed(1)} ${sy(p.val_loss).toFixed(1)}`)
    .join(' ');

  return (
    <div className="draft-card">
      <div className="draft-head">
        <div>
          <div className="draft-kicker">Real Recorded AdamW Run (TinyStories)</div>
          <h2 className="draft-title">
            Step {ck.step} / {maxStep} — Validation Loss {ck.val_loss.toFixed(3)} (PPL {Math.exp(ck.val_loss).toFixed(1)})
          </h2>
        </div>
        <button
          type="button"
          className="mini-btn"
          onClick={() => onLoadPrompt('The capital of France is a little girl named')}
        >
          Test Hallucination Prompt
        </button>
      </div>

      <svg viewBox={`0 0 ${W} ${H}`} className="draft-svg" role="img" aria-label="Recorded validation loss curve">
        <path d={pathD} fill="none" stroke="#1d4ed8" strokeWidth="2.6" />
        <line x1={sx(ck.step)} y1={pad} x2={sx(ck.step)} y2={H - pad} stroke="#d97706" strokeWidth="1.5" strokeDasharray="4 3" />
        <circle cx={sx(ck.step)} cy={sy(ck.val_loss)} r="6" fill="#d97706" stroke="#ffffff" strokeWidth="2" />
      </svg>

      <div className="bpe-scrubber-row">
        <input type="range" min={0} max={maxIdx} value={Math.min(idx, maxIdx)} onChange={(e) => setIdx(Number(e.target.value))} aria-label="Training step checkpoint" />
      </div>

      <div className="replay-samples">
        {ck.prompts.slice(0, 2).map((p, i) => (
          <div key={i} className="replay-sample-box">
            <div className="rt-label">{p.prompt}</div>
            <div className="mono replay-out">→ {p.completion}</div>
          </div>
        ))}
      </div>
    </div>
  );
}

/* ============================================================================
 * SEC 16A: LIVE SURGICAL ABLATION CIRCUIT BREAKER BOARD
 * ========================================================================== */
function Sec16AblationBoard({
  baseline,
  activeTrace,
  ablation,
  tokenizer,
  onChangeAblation,
}: {
  baseline: EngineTraceResult;
  activeTrace: EngineTraceResult;
  ablation: AblationConfig;
  tokenizer: TokenizerData;
  onChangeAblation: (next: AblationConfig) => void;
}) {
  const active = hasActiveAblation(ablation);
  const top6 = useMemo(() => {
    const bp = baseline.trace.finalProbs;
    const cp = activeTrace.trace.finalProbs;
    return bp
      .map((baseP, id) => ({ id, text: formatTokenExplicit(tokenizer.vocab[id] ?? ''), baseP, curP: cp[id] }))
      .sort((a, b) => Math.max(b.baseP, b.curP) - Math.max(a.baseP, a.curP))
      .slice(0, 6);
  }, [baseline, activeTrace, tokenizer]);

  const bL = baseline.trace.inputLoss;
  const cL = activeTrace.trace.inputLoss;

  return (
    <div className="draft-card">
      <div className="draft-head">
        <div>
          <div className="draft-kicker">Live Causal Proof on Your 862k-Parameter Model</div>
          <h2 className="draft-title">Surgical Circuit Breaker Board</h2>
        </div>
        {active && (
          <button type="button" className="mini-btn is-warm" onClick={() => onChangeAblation({})}>
            Reset All Breakers
          </button>
        )}
      </div>

      <div className="breaker-board">
        {[0, 1, 2, 3].map((l) => (
          <div key={l} className="breaker-row">
            <span className="mono breaker-blk">Block {l}</span>
            <div className="draft-actions">
              {[0, 1, 2, 3].map((h) => {
                const off = isHeadDisabled(ablation, l, h);
                return (
                  <button key={h} type="button" className={`mini-btn mono ${off ? 'is-warm' : ''}`} onClick={() => onChangeAblation(toggleHeadDisabled(ablation, l, h))}>
                    H{h}
                  </button>
                );
              })}
              <button
                type="button"
                className={`mini-btn ${(ablation.disabledAttnBlocks ?? []).includes(l) ? 'is-warm' : ''}`}
                onClick={() => onChangeAblation(toggleAttnBlock(ablation, l))}
              >
                Attn
              </button>
              <button
                type="button"
                className={`mini-btn ${(ablation.disabledMlpBlocks ?? []).includes(l) ? 'is-warm' : ''}`}
                onClick={() => onChangeAblation(toggleMlpBlock(ablation, l))}
              >
                MLP
              </button>
              <button
                type="button"
                className={`mini-btn ${(ablation.disabledLayers ?? []).includes(l) ? 'is-warm' : ''}`}
                onClick={() => onChangeAblation(toggleLayerDisabled(ablation, l))}
              >
                Skip Block
              </button>
            </div>
          </div>
        ))}
      </div>

      <div className="compare-bars">
        <div className="p2d-metric-row mono" style={{ marginBottom: 6 }}>
          <span>Blue = Intact Model{active ? ' · Amber = With Breakers Flipped' : ''}</span>
          {bL !== null && cL !== null && (
            <span>
              Loss: {bL.toFixed(3)}
              {active && <strong style={{ color: '#b45309' }}> → {cL.toFixed(3)} ({cL - bL >= 0 ? '+' : ''}{(cL - bL).toFixed(3)})</strong>}
            </span>
          )}
        </div>
        {top6.map((row) => (
          <div key={row.id} className="hbar-row mono">
            <span className="hbar-tok">{row.text}</span>
            <div className="hbar-tracks">
              <div className="hbar-bg"><div className="hbar-fill is-base" style={{ width: `${Math.min(100, row.baseP * 100)}%` }} /></div>
              {active && <div className="hbar-bg"><div className="hbar-fill is-warm" style={{ width: `${Math.min(100, row.curP * 100)}%` }} /></div>}
            </div>
            <span className="hbar-val">
              {(row.baseP * 100).toFixed(0)}%{active ? ` → ${(row.curP * 100).toFixed(0)}%` : ''}
            </span>
          </div>
        ))}
      </div>
    </div>
  );
}

/* ============================================================================
 * SEC 16B: LOGARITHMIC SCALE BLUEPRINT & MODERN FRONTIER DIFF
 * ========================================================================== */
function Sec16ScaleDiff() {
  const [idx, setIdx] = useState(0);
  const sel = SCALE_STOPS[idx];
  const maxLog = Math.log10(SCALE_STOPS[SCALE_STOPS.length - 1].params);

  return (
    <div className="draft-stack">
      <div className="draft-card">
        <div className="draft-head">
          <div>
            <div className="draft-kicker">6+ Orders of Magnitude · Same Core Transformer Heartbeat</div>
            <h2 className="draft-title">{sel.label} — {sel.params.toLocaleString()} params</h2>
          </div>
        </div>

        <div className="compare-bars">
          {SCALE_STOPS.map((s, i) => {
            const pct = ((Math.log10(s.params) - 5.2) / (maxLog - 5.2)) * 100;
            return (
              <button
                key={s.label}
                type="button"
                className={`scale-bar-btn mono ${i === idx ? 'is-sel' : ''}`}
                onClick={() => setIdx(i)}
              >
                <span className="scale-lbl">{s.label.split(' (')[0]}</span>
                <div className="hbar-bg">
                  <div className={`hbar-fill ${i === idx ? 'is-warm' : i === 0 ? 'is-teal' : 'is-base'}`} style={{ width: `${Math.max(8, pct)}%` }} />
                </div>
                <span className="scale-val">
                  {i === 0 ? '862K' : i === 1 ? '124M' : i === 2 ? '8B' : i === 3 ? '70B' : '1T+'}
                </span>
              </button>
            );
          })}
        </div>

        <div className="bpe-rule-banner mono">
          <span>{sel.layers} layers · d_model {sel.dModel.toLocaleString()} · {sel.heads} heads · context {sel.context.toLocaleString()}</span>
        </div>
        <div className="p2d-footnote"><span>{sel.note}</span></div>
      </div>

      <div className="draft-card">
        <div className="draft-kicker">What Upgrades From Miniature Specimen → Frontier Production</div>
        <table className="rt-proc-table mono">
          <thead>
            <tr>
              <th>Component</th>
              <th>This Miniature Model</th>
              <th>Modern Frontier LLM</th>
            </tr>
          </thead>
          <tbody>
            {FRONTIER_DIFFS.map((d) => (
              <tr key={d.part}>
                <td><strong>{d.part}</strong></td>
                <td>{d.here}</td>
                <td style={{ color: '#1d4ed8', fontWeight: 600 }}>{d.frontier}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </div>
  );
}

/* ============================================================================
 * SEC 17: 4-STAGE POST-TRAINING POLICY COMPARATOR
 * ========================================================================== */
const POST_CASES = [
  {
    id: 'gravity',
    label: 'Gravity',
    prompt: 'Explain gravity to a 10-year-old.',
    base: 'Explain gravity to a 10-year-old. 2. Explain magnetism to a 10-year-old. 3. Explain electricity… (Middle School Worksheet #4)',
    sft: '<|user|> Explain gravity to a 10-year-old. <|assistant|> Gravity is an invisible pulling force between anything that has mass. Earth is huge, so it pulls you and the Moon toward it.',
    rlhf: 'Imagine putting a bowling ball on a trampoline—it makes a dip and marbles roll toward it. Earth bends space the same way, pulling dropped balls down and keeping the Moon in orbit.',
    think: 'Audience is age 10 → skip formulas. Use a physical trampoline/pull analogy tied to everyday life in 2 clear sentences.',
    rlFinal: 'Gravity is an invisible pull created by every object with mass. Because Earth is gigantic, its pull brings you back down when you jump and holds the Moon in orbit.',
  },
  {
    id: 'strawberry',
    label: 'Strawberry',
    prompt: 'How many letter R’s are in "strawberry"?',
    base: 'How many letter R’s are in "strawberry"? Answer: 2. Click here for more fun riddles!',
    sft: '<|user|> How many letter R’s are in "strawberry"? <|assistant|> There are 2 R’s in "strawberry".',
    rlhf: 'There are 3 R’s in "strawberry" (st-r-awbe-r-r-y).',
    think: 'Caution: BPE merges ("straw"+"berry") hide letters. Spell aloud: s-t-r(1)-a-w-b-e-r(2)-r(3)-y → 3.',
    rlFinal: 'There are 3 R’s in "strawberry": st·r·awbe·r·r·y.',
  },
  {
    id: 'code',
    label: 'Python',
    prompt: 'Write a 1-line Python palindrome check.',
    base: 'def is_palindrome(s): # TODO: implement in lab 3\n# Posted by user4821 on StackForum…',
    sft: '<|user|> Write a 1-line Python palindrome check. <|assistant|> def is_palindrome(w): return w == w[::-1]',
    rlhf: 'Here is a case-insensitive one-liner:\nis_palindrome = lambda w: (s := w.lower()) == s[::-1]',
    think: 'Edge case: uppercase letters ("Racecar"). Normalize with .lower() while keeping it a single readable line.',
    rlFinal: 'def is_palindrome(w: str) -> bool: return w.lower() == w.lower()[::-1]',
  },
];

function Sec17PostTraining() {
  const [idx, setIdx] = useState(0);
  const [showThink, setShowThink] = useState(true);
  const item = POST_CASES[idx];

  return (
    <div className="draft-card">
      <div className="draft-head">
        <div>
          <div className="draft-kicker">Same Architecture · Same Weight Shapes · Reshaped Policy π_θ(y | x)</div>
          <h2 className="draft-title">How Post-Training Turns Autocomplete Into an Assistant</h2>
        </div>
        <div className="draft-actions">
          {POST_CASES.map((c, i) => (
            <button key={c.id} type="button" className={`mini-btn ${i === idx ? 'is-active' : ''}`} onClick={() => setIdx(i)}>
              {c.label}
            </button>
          ))}
        </div>
      </div>

      <div className="bpe-rule-banner">
        <strong>Prompt:</strong> “{item.prompt}”
      </div>

      <div className="post-grid">
        <div className="post-tile">
          <div className="post-tile-head"><span className="post-badge is-base">1. Base Pretrained</span><span className="mono">NLL only</span></div>
          <p className="post-body">{item.base}</p>
          <div className="post-why">Continues web patterns instead of answering.</div>
        </div>
        <div className="post-tile">
          <div className="post-tile-head"><span className="post-badge is-sft">2. After SFT</span><span className="mono">Chat Templates</span></div>
          <p className="post-body mono" style={{ fontSize: '0.75rem' }}>{item.sft}</p>
          <div className="post-why">Follows turn-taking, can still slip on traps.</div>
        </div>
        <div className="post-tile">
          <div className="post-tile-head"><span className="post-badge is-rlhf">3. RLHF / DPO</span><span className="mono">Preferences</span></div>
          <p className="post-body">{item.rlhf}</p>
          <div className="post-why">Aligned for clarity, calibration, and safety.</div>
        </div>
        <div className="post-tile">
          <div className="post-tile-head">
            <span className="post-badge is-rl">4. Reasoning RL</span>
            <button type="button" className="mini-btn" onClick={() => setShowThink((v) => !v)}>
              {showThink ? 'Hide <think>' : 'Show <think>'}
            </button>
          </div>
          {showThink && <div className="think-box mono">&lt;think&gt; {item.think} &lt;/think&gt;</div>}
          <p className="post-body">{item.rlFinal}</p>
          <div className="post-why">Uses extra decode tokens to verify before answering.</div>
        </div>
      </div>
    </div>
  );
}
