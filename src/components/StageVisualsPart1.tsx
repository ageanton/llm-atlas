import { useEffect, useMemo, useState } from 'react';
import type { VisualId } from '../content/sections';
import { softmax } from '../engine/transformer';
import type {
  AblationConfig,
  ActiveLayerTrace,
  EngineTraceResult,
  TokenizerData,
} from '../engine/types';
import {
  hasResidualAblation,
  isFinalLnDisabled,
  isHeadDisabled,
  toggleAllResiduals,
  toggleFinalLn,
  toggleHeadDisabled,
} from '../state/bookState';
import {
  computeDotProductBreakdown,
  divergingColor,
  formatNum,
  formatToken,
  formatTokenExplicit,
  vectorL2Norm,
} from '../utils/math';
import {
  computeRmsNorm,
  computeVectorStats,
  type BpeStepSnapshot,
} from '../utils/pass2Math';

export interface Part1VisualProps {
  visualId: VisualId;
  prompt: string;
  layer: number;
  head: number;
  queryIdx: number;
  keyIdx: number;
  ablation: AblationConfig;
  baseline: EngineTraceResult;
  activeTrace: EngineTraceResult;
  tokenizer: TokenizerData;
  bpeSteps: BpeStepSnapshot[];
  onSelectQuery: (idx: number) => void;
  onSelectKey: (idx: number) => void;
  onSelectLayer: (layer: number) => void;
  onSelectHead: (head: number) => void;
  onChangeAblation: (next: AblationConfig) => void;
}

/** Shared visual alphabet: horizontal vector barcode strip */
export function VectorBarcode({
  values,
  height = 18,
  highlightIdx = -1,
  limit = values.length,
  onHoverDim,
}: {
  values: number[];
  height?: number;
  highlightIdx?: number;
  limit?: number;
  onHoverDim?: (dim: number | null) => void;
}) {
  const maxAbs = useMemo(() => {
    let m = 1e-5;
    for (const v of values) m = Math.max(m, Math.abs(v));
    return m;
  }, [values]);

  return (
    <div
      className="v-barcode"
      style={{ height }}
      onMouseLeave={() => onHoverDim?.(null)}
    >
      {values.map((v, d) => {
        const faded = d >= limit;
        const isHi = d === highlightIdx;
        return (
          <div
            key={d}
            className={`v-cell ${isHi ? 'is-hi' : ''}`}
            style={{
              backgroundColor: divergingColor(v / maxAbs),
              opacity: faded ? 0.16 : 1,
            }}
            onMouseEnter={() => onHoverDim?.(d)}
            title={`dim ${d}: ${v.toFixed(4)}`}
          />
        );
      })}
    </div>
  );
}

export function StageVisualsPart1(props: Part1VisualProps) {
  switch (props.visualId) {
    case 'v1-chat-template':
      return <Sec1ChatTemplate prompt={props.prompt} tokenCount={props.activeTrace.tokens.length} />;
    case 'v2-bpe-welder':
      return <Sec2BpeWelder steps={props.bpeSteps} />;
    case 'v3-input-tensors':
      return <Sec3InputTensors traceRes={props.activeTrace} />;
    case 'v4-embed-rope':
      return (
        <Sec4EmbedAndRope
          traceRes={props.activeTrace}
          queryIdx={props.queryIdx}
          onSelectQuery={props.onSelectQuery}
        />
      );
    case 'v5-residual-highway':
      return (
        <Sec5ResidualHighway
          baseline={props.baseline}
          activeTrace={props.activeTrace}
          tokenizer={props.tokenizer}
          ablation={props.ablation}
          onChangeAblation={props.onChangeAblation}
        />
      );
    case 'v6-norm-leveler':
      return (
        <Sec6NormLeveler
          traceRes={props.activeTrace}
          layer={props.layer}
          queryIdx={props.queryIdx}
          ablation={props.ablation}
          onSelectLayer={props.onSelectLayer}
          onChangeAblation={props.onChangeAblation}
        />
      );
    case 'v7-attn-gap':
    case 'v7-attn-qk':
    case 'v7-attn-mask':
    case 'v7-attn-value':
    case 'v7-attn-heads':
      return <Sec7SelfAttention {...props} />;
    default:
      return null;
  }
}

/* ============================================================================
 * SEC 1: SPLIT-TRACK CHAT TEMPLATE COMPARISON
 * ========================================================================== */
function Sec1ChatTemplate({
  prompt,
  tokenCount,
}: {
  prompt: string;
  tokenCount: number;
}) {
  const [sysPrompt, setSysPrompt] = useState('You are a clear, concise science tutor.');
  const [includeAssistantTag, setIncludeAssistantTag] = useState(true);

  return (
    <div className="draft-stack">
      <div className="draft-card">
        <div className="draft-head">
          <div>
            <div className="draft-kicker">Why Chat Templates Exist</div>
            <h2 className="draft-title">Raw Document Completer vs. Formatted Assistant Script</h2>
          </div>
          <button
            type="button"
            className={`mini-btn ${includeAssistantTag ? 'is-active' : 'is-warm'}`}
            onClick={() => setIncludeAssistantTag((v) => !v)}
          >
            {includeAssistantTag ? '<|assistant|> Tag: ON' : '<|assistant|> Tag: REMOVED'}
          </button>
        </div>

        <label className="rt-field">
          <span className="rt-label">System instruction prepended before your message</span>
          <input
            className="rt-input"
            value={sysPrompt}
            onChange={(e) => setSysPrompt(e.target.value)}
          />
        </label>

        <div className="draft-two-col">
          <div className="track-box is-muted">
            <div className="track-label mono">Track A · No Chat Template (Raw Text)</div>
            <div className="track-stream mono">
              <span className="track-user">{prompt}</span>
              <span className="track-cont"> … (Model simply continues the story or writes another question — no concept of taking turns.)</span>
            </div>
          </div>

          <div className={`track-box ${includeAssistantTag ? 'is-good' : 'is-warn'}`}>
            <div className="track-label mono">Track B · Serialized Chat Template ({tokenCount} prompt tokens)</div>
            <div className="track-cars mono">
              <span className="car-tag">&lt;|system|&gt;</span>
              <span className="car-body">{sysPrompt}</span>
              <span className="car-tag">&lt;|eot|&gt;</span>
            </div>
            <div className="track-cars mono">
              <span className="car-tag">&lt;|user|&gt;</span>
              <span className="car-body is-strong">{prompt}</span>
              <span className="car-tag">&lt;|eot|&gt;</span>
            </div>
            <div className="track-cars mono">
              {includeAssistantTag ? (
                <>
                  <span className="car-tag is-cliff">&lt;|assistant|&gt;</span>
                  <span className="car-cursor">▍ parked at reply cliff → generates answer</span>
                </>
              ) : (
                <span className="car-warn">Missing &lt;|assistant|&gt; — model doesn’t know it is its turn to reply!</span>
              )}
            </div>
          </div>
        </div>
      </div>
    </div>
  );
}

/* ============================================================================
 * SEC 2: MAGNETIC BPE TILE WELDER + STRAWBERRY X-RAY
 * ========================================================================== */
function Sec2BpeWelder({ steps }: { steps: BpeStepSnapshot[] }) {
  const maxStep = Math.max(0, steps.length - 1);
  const [stepIdx, setStepIdx] = useState(maxStep);
  const [playing, setPlaying] = useState(false);
  const [xray, setXray] = useState(false);

  useEffect(() => {
    setStepIdx(maxStep);
    setPlaying(false);
  }, [maxStep]);

  useEffect(() => {
    if (!playing) return;
    const t = window.setInterval(() => {
      setStepIdx((s) => {
        if (s >= maxStep) {
          setPlaying(false);
          return maxStep;
        }
        return s + 1;
      });
    }, 340);
    return () => window.clearInterval(t);
  }, [playing, maxStep]);

  const cur = steps[Math.min(stepIdx, maxStep)];
  const baseChars = steps[0]?.pieces.length ?? 1;
  if (!cur) return null;
  const ratio = baseChars / Math.max(1, cur.pieces.length);

  return (
    <div className="draft-stack">
      <div className="draft-card">
        <div className="draft-head">
          <div>
            <div className="draft-kicker">Live 414-Rule BPE Replay</div>
            <h2 className="draft-title">
              {baseChars} characters → {cur.pieces.length} tokens ({ratio.toFixed(2)}× shorter)
            </h2>
          </div>
          <div className="draft-actions">
            <button
              type="button"
              className={`mini-btn ${playing ? 'is-active' : ''}`}
              onClick={() => {
                if (playing) setPlaying(false);
                else {
                  if (stepIdx >= maxStep) setStepIdx(0);
                  setPlaying(true);
                }
              }}
            >
              {playing ? 'Pause' : 'Play Merges'}
            </button>
            <button
              type="button"
              className={`mini-btn ${xray ? 'is-warm' : ''}`}
              onClick={() => setXray((v) => !v)}
            >
              {xray ? 'Letter X-Ray: ON' : 'Strawberry X-Ray'}
            </button>
          </div>
        </div>

        <div className="bpe-rule-banner mono">
          {cur.mergedPair ? (
            <>
              <span className="bpe-rank-pill">Rule #{cur.mergeRank}</span>
              <span>
                Fused <strong>“{formatTokenExplicit(cur.mergedPair[0])}”</strong> +{' '}
                <strong>“{formatTokenExplicit(cur.mergedPair[1])}”</strong> →{' '}
                <strong className="bpe-result-hl">“{formatTokenExplicit(cur.mergedResult ?? '')}”</strong>
              </span>
            </>
          ) : (
            <span>Step 0: Raw characters. Scrub right to watch frequent pairs weld into subword IDs.</span>
          )}
        </div>

        <div className="bpe-scrubber-row">
          <div className="p2d-metric-row mono">
            <span>Merge step {cur.step} / {maxStep}</span>
            <span>Attention pairs shrink: {baseChars * baseChars} → {cur.pieces.length * cur.pieces.length}</span>
          </div>
          <input
            type="range"
            min={0}
            max={maxStep}
            value={Math.min(stepIdx, maxStep)}
            onChange={(e) => {
              setPlaying(false);
              setStepIdx(Number(e.target.value));
            }}
            aria-label="BPE merge step"
          />
        </div>

        <div className="bpe-tile-field">
          {cur.pieces.map((piece, idx) => {
            const isFresh = cur.mergedResult !== null && piece === cur.mergedResult;
            const isMulti = piece.length > 1;
            return (
              <div
                key={`${idx}-${piece}`}
                className={`bpe-tile mono ${isFresh ? 'is-fresh' : isMulti ? 'is-merged' : ''} ${
                  xray && isMulti ? 'is-opaque' : ''
                }`}
              >
                {xray && isMulti ? (
                  <span className="xray-solid">1 ATOMIC ID ({piece.length} letters hidden)</span>
                ) : (
                  <>
                    <span>{formatTokenExplicit(piece)}</span>
                    <span className="bpe-tile-len">{piece.length}c</span>
                  </>
                )}
              </div>
            );
          })}
        </div>

        <div className="p2d-footnote">
          <span>Leading dots (<code>·</code>) are spaces glued onto tokens.</span>
          <span>Toggle <strong>Strawberry X-Ray</strong> to see why fused tokens hide individual letters from the Transformer.</span>
        </div>
      </div>
    </div>
  );
}

/* ============================================================================
 * SEC 3: THREE-TRACK SYNCHRONIZED INPUT TENSORS + 64-SLOT DESK
 * ========================================================================== */
function Sec3InputTensors({ traceRes }: { traceRes: EngineTraceResult }) {
  const [showPad, setShowPad] = useState(true);
  const tokens = traceRes.tokens;
  const padCount = showPad ? 4 : 0;

  return (
    <div className="draft-stack">
      <div className="draft-card">
        <div className="draft-head">
          <div>
            <div className="draft-kicker">Three Aligned Tensors Entering Embeddings</div>
            <h2 className="draft-title">
              Token IDs · Position IDs · Attention Mask [1, {tokens.length + padCount}]
            </h2>
          </div>
          <button
            type="button"
            className={`mini-btn ${showPad ? 'is-active' : ''}`}
            onClick={() => setShowPad((v) => !v)}
          >
            {showPad ? 'Hide Batch Padding' : '+ Simulate Batch Padding'}
          </button>
        </div>

        <div className="rt-table-scroll">
          <table className="rt-tensor-table mono">
            <tbody>
              <tr>
                <th>Token</th>
                {tokens.map((t, i) => (
                  <td key={`tx-${i}`}>{formatTokenExplicit(t.text)}</td>
                ))}
                {Array.from({ length: padCount }).map((_, i) => (
                  <td key={`px-${i}`} className="is-pad">&lt;pad&gt;</td>
                ))}
              </tr>
              <tr>
                <th>Token IDs</th>
                {tokens.map((t, i) => (
                  <td key={`id-${i}`} className="is-id">#{t.id}</td>
                ))}
                {Array.from({ length: padCount }).map((_, i) => (
                  <td key={`pi-${i}`} className="is-pad">0</td>
                ))}
              </tr>
              <tr>
                <th>Position IDs</th>
                {tokens.map((_, i) => (
                  <td key={`ps-${i}`}>{i}</td>
                ))}
                {Array.from({ length: padCount }).map((_, i) => (
                  <td key={`pp-${i}`} className="is-pad">{tokens.length + i}</td>
                ))}
              </tr>
              <tr>
                <th>Attention Mask</th>
                {tokens.map((_, i) => (
                  <td key={`mk-${i}`} className="is-mask-on">1 ✓</td>
                ))}
                {Array.from({ length: padCount }).map((_, i) => (
                  <td key={`pm-${i}`} className="is-mask-off">0 ✕</td>
                ))}
              </tr>
            </tbody>
          </table>
        </div>

        {/* 64-slot context window tray */}
        <div className="ctx-meter-wrap">
          <div className="p2d-metric-row mono">
            <span>Context Window Desk (T_max = 64 slots)</span>
            <span>{tokens.length} filled · {64 - tokens.length} open</span>
          </div>
          <div className="ctx-64-grid">
            {Array.from({ length: 64 }).map((_, i) => (
              <div
                key={i}
                className={`ctx-slot ${i < tokens.length ? 'is-filled' : ''}`}
                title={i < tokens.length ? `Slot ${i}: ${formatTokenExplicit(tokens[i].text)}` : `Empty slot ${i}`}
              />
            ))}
          </div>
        </div>
      </div>
    </div>
  );
}

/* ============================================================================
 * SEC 4 (TAB 2): WTE BARCODE + ORDER-FLIP + 2D ROPE CLOCK WHEEL
 * ========================================================================== */
function Sec4EmbedAndRope({
  traceRes,
  queryIdx,
  onSelectQuery,
}: {
  traceRes: EngineTraceResult;
  queryIdx: number;
  onSelectQuery: (idx: number) => void;
}) {
  const [swapped, setSwapped] = useState(false);
  const [slotA, setSlotA] = useState(2);
  const [slotB, setSlotB] = useState(5);

  const tok = traceRes.tokens[queryIdx];
  const wteVec = traceRes.trace.tokEmb[queryIdx];
  const wpeVec = traceRes.trace.posEmb[queryIdx];
  const h0Vec = useMemo(() => wteVec.map((v, i) => v + wpeVec[i]), [wteVec, wpeVec]);

  const degStep = 18;
  const angA = (slotA * degStep * Math.PI) / 180;
  const angB = (slotB * degStep * Math.PI) / 180;
  const deltaSlots = slotB - slotA;
  const cx = 110;
  const cy = 110;
  const rad = 82;

  const words = swapped
    ? ['The', 'ball', 'chased', 'the', 'dog']
    : ['The', 'dog', 'chased', 'the', 'ball'];

  return (
    <div className="draft-stack">
      {/* Live wte + wpe = h0 barcodes */}
      <div className="draft-card">
        <div className="draft-head">
          <div>
            <div className="draft-kicker">Token Meaning + Slot Position → Starting Residual Stream</div>
            <h2 className="draft-title">
              “{formatToken(tok.text)}” (Token #{tok.id}, Slot {queryIdx}) — 128 Real Floats
            </h2>
          </div>
        </div>

        <div className="barcode-eq-stack">
          <div className="barcode-row">
            <span className="barcode-lbl mono">wte[#{tok.id}]</span>
            <VectorBarcode values={wteVec} height={22} />
          </div>
          <div className="barcode-op mono">+</div>
          <div className="barcode-row">
            <span className="barcode-lbl mono">wpe[{queryIdx}]</span>
            <VectorBarcode values={wpeVec} height={22} />
          </div>
          <div className="barcode-op mono">=</div>
          <div className="barcode-row">
            <span className="barcode-lbl mono" style={{ color: '#0f766e', fontWeight: 700 }}>h₀[{queryIdx}]</span>
            <VectorBarcode values={h0Vec} height={24} />
          </div>
        </div>

        <div className="inline-tok-strip">
          {traceRes.tokens.map((t, i) => (
            <button
              key={`${t.start}-${i}`}
              type="button"
              className={`tok-btn mono ${i === queryIdx ? 'is-query' : ''}`}
              onClick={() => onSelectQuery(i)}
            >
              {formatToken(t.text)}
            </button>
          ))}
        </div>
      </div>

      {/* Order-Blind Flip + Interactive 2D RoPE Clock */}
      <div className="draft-two-col">
        <div className="draft-card">
          <div className="draft-head">
            <div>
              <div className="draft-kicker">Why Order Must Be Stamped</div>
              <h2 className="draft-title">Bag-of-Vectors Symmetry</h2>
            </div>
            <button type="button" className="mini-btn" onClick={() => setSwapped((v) => !v)}>
              Swap “dog” ↔ “ball”
            </button>
          </div>
          <div className="order-row">
            {words.map((w, i) => (
              <div
                key={`${w}-${i}`}
                className={`order-chip ${w === 'dog' ? 'is-dog' : w === 'ball' ? 'is-ball' : ''}`}
              >
                <span className="mono order-pos">slot {i}</span>
                <strong>{w}</strong>
              </div>
            ))}
          </div>
          <div className="p2d-footnote">
            <span>Both sentences pass the exact same 5 token vectors into Attention. Without position info, the model cannot tell who chased whom.</span>
          </div>
        </div>

        <div className="draft-card">
          <div className="draft-head">
            <div>
              <div className="draft-kicker">Modern Frontier Upgrade</div>
              <h2 className="draft-title">RoPE Clock Face (Δ = {deltaSlots} slots)</h2>
            </div>
            <button
              type="button"
              className="mini-btn"
              onClick={() => {
                setSlotA((a) => (a + 5) % 20);
                setSlotB((b) => (b + 5) % 20);
              }}
            >
              Shift Both +5
            </button>
          </div>

          <div className="rope-layout">
            <svg viewBox="0 0 220 220" className="rope-svg" role="img" aria-label="2D RoPE rotation clock">
              <circle cx={cx} cy={cy} r={rad} fill="#f8fafc" stroke="#cbd5e1" strokeWidth="1.5" />
              {Array.from({ length: 20 }).map((_, i) => {
                const a = (i * degStep * Math.PI) / 180;
                return (
                  <line
                    key={i}
                    x1={cx + Math.cos(a) * (rad - 6)}
                    y1={cy + Math.sin(a) * (rad - 6)}
                    x2={cx + Math.cos(a) * rad}
                    y2={cy + Math.sin(a) * rad}
                    stroke="#94a3b8"
                    strokeWidth="1.2"
                  />
                );
              })}
              {/* Hand A */}
              <line
                x1={cx}
                y1={cy}
                x2={cx + Math.cos(angA) * (rad - 10)}
                y2={cy + Math.sin(angA) * (rad - 10)}
                stroke="#1d4ed8"
                strokeWidth="3.2"
                strokeLinecap="round"
              />
              {/* Hand B */}
              <line
                x1={cx}
                y1={cy}
                x2={cx + Math.cos(angB) * (rad - 10)}
                y2={cy + Math.sin(angB) * (rad - 10)}
                stroke="#d97706"
                strokeWidth="3.2"
                strokeLinecap="round"
              />
              <circle cx={cx} cy={cy} r="4.5" fill="#0f172a" />
            </svg>

            <div className="rope-controls mono">
              <label className="circuit-slider-item">
                <span style={{ color: '#1d4ed8' }}>Slot A = {slotA} ({slotA * degStep}°)</span>
                <input type="range" min={0} max={19} value={slotA} onChange={(e) => setSlotA(Number(e.target.value))} />
              </label>
              <label className="circuit-slider-item">
                <span style={{ color: '#b45309' }}>Slot B = {slotB} ({slotB * degStep}°)</span>
                <input type="range" min={0} max={19} value={slotB} onChange={(e) => setSlotB(Number(e.target.value))} />
              </label>
              <div className="rope-readout">
                Angle Δθ = <strong>{deltaSlots * degStep}°</strong><br />
                cos(Δθ) = <strong>{Math.cos(angB - angA).toFixed(3)}</strong>
              </div>
              <span className="p2d-footnote">Click “Shift Both +5” — the angle stays frozen!</span>
            </div>
          </div>
        </div>
      </div>
    </div>
  );
}

/* ============================================================================
 * SEC 5: LIVE RESIDUAL HIGHWAY SCHEMATIC + ADD VS. OVERWRITE SWITCH
 * ========================================================================== */
function Sec5ResidualHighway({
  baseline,
  activeTrace,
  tokenizer,
  ablation,
  onChangeAblation,
}: {
  baseline: EngineTraceResult;
  activeTrace: EngineTraceResult;
  tokenizer: TokenizerData;
  ablation: AblationConfig;
  onChangeAblation: (next: AblationConfig) => void;
}) {
  const cut = hasResidualAblation(ablation);
  const last = activeTrace.tokens.length - 1;

  const blockNorms = [0, 1, 2, 3].map((l) => {
    const lt = activeTrace.trace.layers[l];
    if (lt.skipped) return { l, attn: 0, mlp: 0, hOut: vectorL2Norm(lt.residualOut[last]) };
    return {
      l,
      attn: vectorL2Norm(lt.attn.output[last]),
      mlp: vectorL2Norm(lt.mlp.output[last]),
      hOut: vectorL2Norm(lt.residualAfterMlp[last]),
    };
  });

  const top5 = useMemo(() => {
    const bp = baseline.trace.finalProbs;
    const cp = activeTrace.trace.finalProbs;
    return bp
      .map((baseP, id) => ({ id, text: formatTokenExplicit(tokenizer.vocab[id] ?? ''), baseP, curP: cp[id] }))
      .sort((a, b) => Math.max(b.baseP, b.curP) - Math.max(a.baseP, a.curP))
      .slice(0, 5);
  }, [baseline, activeTrace, tokenizer]);

  const baseLoss = baseline.trace.inputLoss;
  const curLoss = activeTrace.trace.inputLoss;

  return (
    <div className="draft-stack">
      <div className="draft-card">
        <div className="draft-head">
          <div>
            <div className="draft-kicker">Shared Linear Communication Bus</div>
            <h2 className="draft-title">
              {cut ? 'Highway Severed (Overwrite Mode — Predictions Shatter!)' : 'Unbroken Residual Stream (Every Block Adds Δ)'}
            </h2>
          </div>
          <button
            type="button"
            className={`primary-btn ${cut ? 'is-danger-btn' : ''}`}
            onClick={() => onChangeAblation(toggleAllResiduals(ablation))}
          >
            {cut ? 'Reconnect: Add (x + Δ)' : 'Break It: Overwrite (Cut Skip)'}
          </button>
        </div>

        {/* Crisp Horizontal Schematic SVG */}
        <svg viewBox="0 0 760 175" className="draft-svg" role="img" aria-label="Residual stream highway across 4 Transformer blocks">
          {/* Main horizontal residual bus */}
          <line
            x1="28"
            y1="132"
            x2="732"
            y2="132"
            stroke={cut ? '#dc2626' : '#1d4ed8'}
            strokeWidth={cut ? 2.5 : 4.5}
            strokeDasharray={cut ? '6 8' : undefined}
          />
          <text x="28" y="156" fontSize="11" fontFamily="monospace" fill="#475569">h₀ [T×128]</text>
          <text x="668" y="156" fontSize="11" fontFamily="monospace" fill="#0f766e">h₄ → LN_f</text>

          {blockNorms.map((b, i) => {
            const x = 92 + i * 165;
            return (
              <g key={b.l}>
                <rect x={x - 10} y="16" width="136" height="86" rx="8" fill={cut ? '#fff7ed' : '#f8fafc'} stroke={cut ? '#fdba74' : '#cbd5e1'} strokeWidth="1.5" />
                <text x={x + 58} y="34" textAnchor="middle" fontSize="11" fontWeight="700" fill="#0f172a">Block {b.l}</text>

                {/* Attention sub-box */}
                <rect x={x} y="44" width="52" height="46" rx="5" fill="#eff6ff" stroke="#93c5fd" />
                <text x={x + 26} y="62" textAnchor="middle" fontSize="10" fontWeight="700" fill="#1d4ed8">Attn</text>
                <text x={x + 26} y="78" textAnchor="middle" fontSize="9.5" fontFamily="monospace" fill="#1e40af">‖Δ‖ {b.attn.toFixed(1)}</text>

                {/* MLP sub-box */}
                <rect x={x + 62} y="44" width="52" height="46" rx="5" fill="#fff7ed" stroke="#fdba74" />
                <text x={x + 88} y="62" textAnchor="middle" fontSize="10" fontWeight="700" fill="#b45309">MLP</text>
                <text x={x + 88} y="78" textAnchor="middle" fontSize="9.5" fontFamily="monospace" fill="#9a3412">‖Δ‖ {b.mlp.toFixed(1)}</text>

                {/* Vertical taps into the highway */}
                <line x1={x + 26} y1="90" x2={x + 26} y2="122" stroke="#2563eb" strokeWidth="1.8" />
                <line x1={x + 88} y1="90" x2={x + 88} y2="122" stroke="#d97706" strokeWidth="1.8" />

                {/* Plus junctions */}
                <circle cx={x + 26} cy="132" r="9" fill={cut ? '#fef2f2' : '#ffffff'} stroke={cut ? '#dc2626' : '#1d4ed8'} strokeWidth="1.8" />
                <text x={x + 26} y="136" textAnchor="middle" fontSize="11" fontWeight="700" fill={cut ? '#dc2626' : '#1d4ed8'}>{cut ? '×' : '+'}</text>

                <circle cx={x + 88} cy="132" r="9" fill={cut ? '#fef2f2' : '#ffffff'} stroke={cut ? '#dc2626' : '#d97706'} strokeWidth="1.8" />
                <text x={x + 88} y="136" textAnchor="middle" fontSize="11" fontWeight="700" fill={cut ? '#dc2626' : '#b45309'}>{cut ? '×' : '+'}</text>
              </g>
            );
          })}
        </svg>

        {/* Live before vs after probability proof */}
        <div className="compare-bars">
          <div className="p2d-metric-row mono" style={{ marginBottom: 6 }}>
            <span>Live Next-Token Probabilities (Blue = Intact Highway{cut ? ' · Orange = Highway Severed' : ''})</span>
            {baseLoss !== null && curLoss !== null && (
              <span>
                Loss: <strong>{baseLoss.toFixed(3)}</strong>
                {cut && <strong style={{ color: '#dc2626' }}> → {curLoss.toFixed(3)} (+{(curLoss - baseLoss).toFixed(3)})</strong>}
              </span>
            )}
          </div>
          {top5.map((row) => (
            <div key={row.id} className="hbar-row mono">
              <span className="hbar-tok">{row.text}</span>
              <div className="hbar-tracks">
                <div className="hbar-bg">
                  <div className="hbar-fill is-base" style={{ width: `${Math.min(100, row.baseP * 100)}%` }} />
                </div>
                {cut && (
                  <div className="hbar-bg">
                    <div className="hbar-fill is-warm" style={{ width: `${Math.min(100, row.curP * 100)}%` }} />
                  </div>
                )}
              </div>
              <span className="hbar-val">
                {(row.baseP * 100).toFixed(1)}%{cut ? ` → ${(row.curP * 100).toFixed(1)}%` : ''}
              </span>
            </div>
          ))}
        </div>
      </div>
    </div>
  );
}

/* ============================================================================
 * SEC 6: LIVE 128-CHANNEL SIGNAL LEVELER (LAYERNORM VS. RMSNORM)
 * ========================================================================== */
function Sec6NormLeveler({
  traceRes,
  layer,
  queryIdx,
  ablation,
  onSelectLayer,
  onChangeAblation,
}: {
  traceRes: EngineTraceResult;
  layer: number;
  queryIdx: number;
  ablation: AblationConfig;
  onSelectLayer: (l: number) => void;
  onChangeAblation: (next: AblationConfig) => void;
}) {
  const [overlayRms, setOverlayRms] = useState(true);
  const lt = traceRes.trace.layers[layer];
  const lnFOff = isFinalLnDisabled(ablation);

  if (lt.skipped) {
    return (
      <div className="draft-card">
        <div className="draft-title">Block {layer} is currently skipped by Ablation.</div>
      </div>
    );
  }

  const rawVec = lt.residualBeforeAttn[queryIdx];
  const lnVec = lt.ln1Out[queryIdx];
  const rmsVec = computeRmsNorm(rawVec);
  const rawSt = computeVectorStats(rawVec);
  const lnSt = computeVectorStats(lnVec);

  let maxRaw = 1e-5;
  for (const v of rawVec) maxRaw = Math.max(maxRaw, Math.abs(v));
  let maxOut = 1e-5;
  for (const v of lnVec) maxOut = Math.max(maxOut, Math.abs(v));
  for (const v of rmsVec) maxOut = Math.max(maxOut, Math.abs(v));

  const W = 740;
  const H = 128;
  const midY = H / 2;

  return (
    <div className="draft-stack">
      <div className="draft-card">
        <div className="draft-head">
          <div>
            <div className="draft-kicker">Automatic Volume Leveler · Block {layer}</div>
            <h2 className="draft-title">
              Token “{formatToken(traceRes.tokens[queryIdx].text)}” — 128 Channels Before vs. After Normalization
            </h2>
          </div>
          <div className="draft-actions">
            {[0, 1, 2, 3].map((l) => (
              <button
                key={l}
                type="button"
                className={`mini-btn mono ${l === layer ? 'is-active' : ''}`}
                onClick={() => onSelectLayer(l)}
              >
                B{l}
              </button>
            ))}
            <button
              type="button"
              className={`mini-btn ${overlayRms ? 'is-active' : ''}`}
              onClick={() => setOverlayRms((v) => !v)}
            >
              {overlayRms ? 'RMSNorm Overlay: ON' : 'Compare RMSNorm'}
            </button>
            <button
              type="button"
              className={`mini-btn ${lnFOff ? 'is-warm' : ''}`}
              onClick={() => onChangeAblation(toggleFinalLn(ablation))}
            >
              {lnFOff ? 'Final LN_f: OFF' : 'Disable Final LN_f'}
            </button>
          </div>
        </div>

        {/* Raw input waveform */}
        <div className="wave-block">
          <div className="p2d-metric-row mono">
            <span>1. Raw Residual Entering LN₁ (unbounded drift)</span>
            <span>mean = {formatNum(rawSt.mean, 3)} · std = {formatNum(rawSt.std, 3)} · range [{formatNum(rawSt.min, 2)}, {formatNum(rawSt.max, 2)}]</span>
          </div>
          <svg viewBox={`0 0 ${W} ${H}`} className="draft-svg">
            <line x1="0" y1={midY} x2={W} y2={midY} stroke="#cbd5e1" strokeWidth="1" />
            {rawVec.map((v, i) => {
              const bh = (Math.abs(v) / maxRaw) * (midY - 8);
              const x = (i / rawVec.length) * W;
              return (
                <rect
                  key={i}
                  x={x}
                  y={v >= 0 ? midY - bh : midY}
                  width={W / rawVec.length - 1}
                  height={Math.max(1, bh)}
                  fill={v >= 0 ? '#d97706' : '#3b82f6'}
                  opacity="0.85"
                />
              );
            })}
          </svg>
        </div>

        {/* Normalized output waveform + optional RMSNorm overlay */}
        <div className="wave-block">
          <div className="p2d-metric-row mono">
            <span>2. After Pre-LayerNorm {overlayRms ? '+ Teal RMSNorm Overlay' : '(+ learned γ, β)'}</span>
            <span>mean = {formatNum(lnSt.mean, 3)} · std = {formatNum(lnSt.std, 3)} · range [{formatNum(lnSt.min, 2)}, {formatNum(lnSt.max, 2)}]</span>
          </div>
          <svg viewBox={`0 0 ${W} ${H}`} className="draft-svg">
            <line x1="0" y1={midY} x2={W} y2={midY} stroke="#cbd5e1" strokeWidth="1" />
            {lnVec.map((v, i) => {
              const bh = (Math.abs(v) / maxOut) * (midY - 8);
              const x = (i / lnVec.length) * W;
              return (
                <rect
                  key={i}
                  x={x}
                  y={v >= 0 ? midY - bh : midY}
                  width={W / lnVec.length - 1}
                  height={Math.max(1, bh)}
                  fill="#1d4ed8"
                  opacity="0.72"
                />
              );
            })}
            {overlayRms && (
              <polyline
                fill="none"
                stroke="#0f766e"
                strokeWidth="1.8"
                points={rmsVec
                  .map((v, i) => {
                    const x = ((i + 0.5) / rmsVec.length) * W;
                    const y = midY - (v / maxOut) * (midY - 8);
                    return `${x.toFixed(1)},${y.toFixed(1)}`;
                  })
                  .join(' ')}
              />
            )}
          </svg>
        </div>

        <div className="p2d-footnote">
          <span>Notice how closely the teal <strong>RMSNorm</strong> polyline tracks blue LayerNorm—skipping mean subtraction saves GPU passes while keeping the same stability.</span>
        </div>
      </div>
    </div>
  );
}

/* ============================================================================
 * SEC 7: 5-STEP PROGRESSIVE 2D SELF-ATTENTION CHOREOGRAPHY
 * ========================================================================== */
function Sec7SelfAttention(props: Part1VisualProps) {
  const {
    visualId,
    layer,
    head,
    queryIdx,
    keyIdx,
    ablation,
    baseline,
    activeTrace,
    tokenizer,
    onSelectQuery,
    onSelectKey,
    onSelectLayer,
    onSelectHead,
    onChangeAblation,
  } = props;

  const [hoverDim, setHoverDim] = useState<number | null>(null);
  const [sweepDim, setSweepDim] = useState<number>(32);
  const [sweepPlaying, setSweepPlaying] = useState<boolean>(false);
  const [showRawScores, setShowRawScores] = useState<boolean>(false);
  const [brokenZeroMask, setBrokenZeroMask] = useState<boolean>(false);
  const [pourProgress, setPourProgress] = useState<number>(1);
  const [pourPlaying, setPourPlaying] = useState<boolean>(false);

  useEffect(() => {
    setSweepPlaying(false);
    setSweepDim(32);
    setPourPlaying(false);
    setPourProgress(1);
    setBrokenZeroMask(false);
  }, [visualId]);

  useEffect(() => {
    if (!sweepPlaying) return;
    const t = window.setInterval(() => {
      setSweepDim((d) => {
        if (d >= 32) {
          setSweepPlaying(false);
          return 32;
        }
        return d + 1;
      });
    }, 95);
    return () => window.clearInterval(t);
  }, [sweepPlaying]);

  useEffect(() => {
    if (!pourPlaying) return;
    const t = window.setInterval(() => {
      setPourProgress((p) => {
        const next = Math.min(1, p + 0.04);
        if (next >= 1) setPourPlaying(false);
        return next;
      });
    }, 40);
    return () => window.clearInterval(t);
  }, [pourPlaying]);

  const lt = activeTrace.trace.layers[layer];
  if (lt.skipped) {
    return (
      <div className="draft-card">
        <div className="draft-title">Block {layer} is disabled by Ablation.</div>
      </div>
    );
  }
  const active: ActiveLayerTrace = lt;
  const tokens = activeTrace.tokens;
  const T = tokens.length;
  const qTok = formatToken(tokens[queryIdx].text);
  const kTok = formatToken(tokens[keyIdx].text);

  // Common compact Block/Head bar
  const blockHeadBar = (
    <div className="draft-actions">
      <span className="dock-label">Block</span>
      {[0, 1, 2, 3].map((l) => (
        <button key={l} type="button" className={`mini-btn mono ${l === layer ? 'is-active' : ''}`} onClick={() => onSelectLayer(l)}>
          {l}
        </button>
      ))}
      {visualId !== 'v7-attn-heads' && visualId !== 'v7-attn-gap' && (
        <>
          <span className="dock-label" style={{ marginLeft: 4 }}>Head</span>
          {[0, 1, 2, 3].map((h) => {
            const off = isHeadDisabled(ablation, layer, h);
            return (
              <button
                key={h}
                type="button"
                className={`mini-btn mono ${off ? 'is-warm' : h === head ? 'is-active' : ''}`}
                onClick={() => onSelectHead(h)}
              >
                H{h}
              </button>
            );
          })}
        </>
      )}
    </div>
  );

  // STEP 1: The Isolated Context Gap
  if (visualId === 'v7-attn-gap') {
    const topId = activeTrace.trace.greedyNextTokenId;
    return (
      <div className="draft-card">
        <div className="draft-head">
          <div>
            <div className="draft-kicker">Step 1 of 5 · The Context Problem</div>
            <h2 className="draft-title">Right now, “{qTok}” sits in isolation — who does it refer to?</h2>
          </div>
        </div>

        <div className="gap-sentence">
          {tokens.map((tok, i) => (
            <button
              key={`${tok.start}-${i}`}
              type="button"
              className={`gap-word mono ${i === queryIdx ? 'is-isolated' : ''}`}
              onClick={() => onSelectQuery(i)}
            >
              {i === queryIdx && <span className="gap-badge">? Needs earlier clues</span>}
              <span>{formatToken(tok.text)}</span>
            </button>
          ))}
        </div>

        <div className="p2d-footnote">
          <span>Every other layer (LayerNorm, MLP) acts on one word alone. Step forward to <strong>2. One Q·K</strong> to watch “{qTok}” query an earlier word.</span>
          <span className="mono">Current full-model guess: “{formatTokenExplicit(tokenizer.vocab[topId] ?? '')}”</span>
        </div>
      </div>
    );
  }

  // STEP 2: One Q · K Scaled Dot Product (32 cells, hoverable + kinetic sweep)
  if (visualId === 'v7-attn-qk') {
    const qVec = active.attn.q[head][queryIdx];
    const kVec = active.attn.k[head][keyIdx];
    const bd = computeDotProductBreakdown(qVec, kVec);
    let runningDot = 0;
    for (let d = 0; d < sweepDim; d++) runningDot += bd.products[d];
    const runningScaled = runningDot / bd.scaleDivisor;

    return (
      <div className="draft-card">
        <div className="draft-head">
          <div>
            <div className="draft-kicker">Step 2 of 5 · One Single Pair Comparison</div>
            <h2 className="draft-title">
              Query “{qTok}” · Key “{kTok}” ÷ √32 ={' '}
              <span className="mono" style={{ color: runningScaled >= 0 ? '#b45309' : '#1d4ed8' }}>
                {runningScaled >= 0 ? '+' : ''}{runningScaled.toFixed(3)}
              </span>
            </h2>
          </div>
          {blockHeadBar}
        </div>

        <div className="draft-actions">
          <button
            type="button"
            className={`mini-btn ${sweepPlaying ? 'is-active' : ''}`}
            onClick={() => {
              if (sweepPlaying) setSweepPlaying(false);
              else {
                setSweepDim(1);
                setSweepPlaying(true);
              }
            }}
          >
            {sweepPlaying ? 'Pause Sweep' : 'Sweep Dims 0 → 31'}
          </button>
          <label className="hud-slider mono">
            <span>Accumulated: {sweepDim}/32</span>
            <input
              type="range"
              min={1}
              max={32}
              value={sweepDim}
              onChange={(e) => {
                setSweepPlaying(false);
                setSweepDim(Number(e.target.value));
              }}
            />
          </label>
          <span className="mono" style={{ fontSize: '0.75rem', color: '#475569' }}>
            {hoverDim !== null
              ? `dim ${hoverDim}: q(${formatNum(qVec[hoverDim], 2)}) × k(${formatNum(kVec[hoverDim], 2)}) = ${formatNum(bd.products[hoverDim], 3)}`
              : 'Hover any cell below to inspect q[d] × k[d]'}
          </span>
        </div>

        <div className="barcode-eq-stack">
          <div className="barcode-row">
            <span className="barcode-lbl mono" style={{ color: '#1d4ed8' }}>Q(“{qTok}”)</span>
            <VectorBarcode
              values={qVec}
              height={28}
              highlightIdx={hoverDim ?? sweepDim - 1}
              limit={sweepDim}
              onHoverDim={setHoverDim}
            />
          </div>
          <div className="barcode-op mono">× (pair by pair across 32 dims)</div>
          <div className="barcode-row">
            <span className="barcode-lbl mono" style={{ color: '#0f766e' }}>K(“{kTok}”)</span>
            <VectorBarcode
              values={kVec}
              height={28}
              highlightIdx={hoverDim ?? sweepDim - 1}
              limit={sweepDim}
              onHoverDim={setHoverDim}
            />
          </div>
          <div className="barcode-op mono">= alignment votes (amber + agree, blue − disagree)</div>
          <div className="barcode-row">
            <span className="barcode-lbl mono" style={{ color: '#b45309' }}>q[d] · k[d]</span>
            <VectorBarcode
              values={bd.products}
              height={32}
              highlightIdx={hoverDim ?? sweepDim - 1}
              limit={sweepDim}
              onHoverDim={setHoverDim}
            />
          </div>
        </div>

        <div className="qk-summary-strip mono">
          <span>+ votes: +{bd.positiveVotes.toFixed(2)}</span>
          <span>− votes: {bd.negativeVotes.toFixed(2)}</span>
          <span>sum = {runningDot.toFixed(3)}</span>
          <span>÷ √32 (5.66) = <strong>{runningScaled.toFixed(3)}</strong></span>
        </div>

        <div className="inline-tok-strip">
          <span className="dock-label">Compare Key:</span>
          {tokens.map((t, i) => (
            <button
              key={`${t.start}-${i}`}
              type="button"
              disabled={i > queryIdx}
              className={`tok-btn mono ${i === queryIdx ? 'is-query' : i === keyIdx ? 'is-key' : ''}`}
              onClick={() => onSelectKey(i)}
            >
              {formatToken(t.text)}
            </button>
          ))}
        </div>
      </div>
    );
  }

  // STEP 3: Causal Mask Shutter & Softmax (+ Broken Mask = 0 Live Proof)
  if (visualId === 'v7-attn-mask') {
    const rawRow = active.attn.rawScores[head][queryIdx];
    const validSoft = active.attn.attnWeights[head][queryIdx];
    const hasFuture = queryIdx < T - 1;
    const brokenActive = brokenZeroMask && hasFuture;
    const displaySoft = brokenActive
      ? softmax(rawRow.map((v, c) => (c > queryIdx ? 0 : v)))
      : validSoft;

    let maxAbsRaw = 1e-5;
    for (let c = 0; c < T; c++) if (c <= queryIdx) maxAbsRaw = Math.max(maxAbsRaw, Math.abs(rawRow[c]));
    const leakedPct = brokenActive
      ? displaySoft.slice(queryIdx + 1).reduce((a, b) => a + b, 0) * 100
      : 0;

    return (
      <div className="draft-card">
        <div className="draft-head">
          <div>
            <div className="draft-kicker">Step 3 of 5 · Arrow of Time & 100% Budget</div>
            <h2 className="draft-title">
              Row for “{qTok}” — {brokenActive ? `BROKEN MASK: ${leakedPct.toFixed(1)}% Leaked to Future!` : showRawScores ? 'Raw QKᵀ / √32 Scores' : 'Causal-Masked Softmax Weights (Sum = 100%)'}
            </h2>
          </div>
          {blockHeadBar}
        </div>

        <div className="draft-actions">
          <button type="button" className={`mini-btn ${showRawScores ? 'is-active' : ''}`} onClick={() => setShowRawScores((v) => !v)}>
            {showRawScores ? 'View: Raw Scores' : 'View: Softmax %'}
          </button>
          <button
            type="button"
            className={`mini-btn ${brokenZeroMask ? 'is-warm' : ''}`}
            onClick={() => {
              if (queryIdx >= T - 1 && T > 3) onSelectQuery(T - 4);
              setBrokenZeroMask((v) => !v);
            }}
          >
            {brokenZeroMask ? 'Mask = 0 (Broken!)' : 'Test Mask = 0 (Why −∞?)'}
          </button>
        </div>

        <div className="mask-bar-stage">
          {tokens.map((tok, c) => {
            const isFuture = c > queryIdx;
            const p = displaySoft[c];
            const s = rawRow[c];
            const hPct = showRawScores
              ? isFuture
                ? brokenActive
                  ? 8
                  : 0
                : Math.max(6, (Math.abs(s) / maxAbsRaw) * 100)
              : Math.max(isFuture && !brokenActive ? 0 : 4, p * 100);

            return (
              <button
                key={`${tok.start}-${c}`}
                type="button"
                className={`mask-col ${isFuture ? 'is-future' : ''} ${c === queryIdx ? 'is-q' : ''}`}
                onClick={() => onSelectQuery(c)}
              >
                <span className="mask-val mono">
                  {isFuture && !brokenActive
                    ? '−∞'
                    : showRawScores
                      ? isFuture
                        ? '0.0'
                        : s.toFixed(1)
                      : `${(p * 100).toFixed(0)}%`}
                </span>
                <div className="mask-track">
                  {isFuture && !brokenActive ? (
                    <div className="mask-shutter" />
                  ) : (
                    <div
                      className={`mask-fill ${
                        isFuture && brokenActive
                          ? 'is-leak'
                          : showRawScores && s < 0
                            ? 'is-neg'
                            : ''
                      }`}
                      style={{ height: `${hPct}%` }}
                    />
                  )}
                </div>
                <span className="mask-tok mono">{formatToken(tok.text)}</span>
              </button>
            );
          })}
        </div>

        <div className="p2d-footnote">
          <span>Click any middle word above to move the Causal Mask shutter.</span>
          <span>With <strong>Mask = 0</strong>, future words get exp(0) = 1 and steal real attention probability!</span>
        </div>
      </div>
    );
  }

  // STEP 4: Value Pour (A · V) — Curved ribbons literally pouring into Q's vector
  if (visualId === 'v7-attn-value') {
    const weightsRow = active.attn.attnWeights[head][queryIdx];
    const vMat = active.attn.v[head];
    const outVec = active.attn.weightedV[head][queryIdx];
    const headOff = isHeadDisabled(ablation, layer, head);

    const top4 = weightsRow
      .slice(0, queryIdx + 1)
      .map((w, idx) => ({ idx, w, vec: vMat[idx] }))
      .sort((a, b) => b.w - a.w)
      .slice(0, 4);

    return (
      <div className="draft-card">
        <div className="draft-head">
          <div>
            <div className="draft-kicker">Step 4 of 5 · Copying Meaning (A · V)</div>
            <h2 className="draft-title">
              Pouring Weighted Value Vectors Into “{qTok}”
            </h2>
          </div>
          {blockHeadBar}
        </div>

        <div className="draft-actions">
          <button
            type="button"
            className={`mini-btn ${pourPlaying ? 'is-active' : ''}`}
            onClick={() => {
              if (pourPlaying) setPourPlaying(false);
              else {
                setPourProgress(0);
                setPourPlaying(true);
              }
            }}
          >
            {pourPlaying ? 'Pouring…' : 'Animate Value Pour'}
          </button>
          <label className="hud-slider mono">
            <span>Mix {Math.round(pourProgress * 100)}%</span>
            <input
              type="range"
              min={0}
              max={1}
              step={0.02}
              value={pourProgress}
              onChange={(e) => {
                setPourPlaying(false);
                setPourProgress(Number(e.target.value));
              }}
            />
          </label>
          <button
            type="button"
            className={`mini-btn ${headOff ? 'is-warm' : ''}`}
            onClick={() => onChangeAblation(toggleHeadDisabled(ablation, layer, head))}
          >
            {headOff ? `Head ${head} Muted` : `Mute Head ${head}`}
          </button>
        </div>

        <div className="pour-grid">
          <div className="pour-sources">
            {top4.map((item) => (
              <div key={item.idx} className="pour-src-row">
                <div className="pour-src-meta mono">
                  <strong>V(“{formatToken(tokens[item.idx].text)}”)</strong>
                  <span>{(item.w * 100).toFixed(1)}%</span>
                </div>
                <VectorBarcode values={item.vec} height={18} />
              </div>
            ))}
          </div>

          {/* Crisp SVG flow ribbons */}
          <svg viewBox="0 0 120 200" className="pour-ribbons" aria-hidden="true">
            {top4.map((item, idx) => {
              const y0 = 26 + idx * 50;
              const sw = headOff ? 1.5 : Math.max(2, item.w * 18);
              return (
                <path
                  key={item.idx}
                  d={`M 0 ${y0} C 55 ${y0}, 65 100, 120 100`}
                  fill="none"
                  stroke={headOff ? '#cbd5e1' : idx === 0 ? '#d97706' : '#2563eb'}
                  strokeWidth={sw}
                  strokeDasharray="160"
                  strokeDashoffset={(1 - pourProgress) * 160}
                  opacity={headOff ? 0.35 : 0.78}
                />
              );
            })}
          </svg>

          <div className="pour-dest">
            <div className="pour-src-meta mono">
              <strong style={{ color: headOff ? '#b45309' : '#0f766e' }}>
                {headOff ? 'A·V = 0 (Muted)' : `Blended A·V for “${qTok}”`}
              </strong>
              <span>→ W_o → + Highway</span>
            </div>
            <div style={{ opacity: headOff ? 0.25 : 0.2 + pourProgress * 0.8 }}>
              <VectorBarcode values={outVec} height={30} />
            </div>
            <div className="p2d-footnote" style={{ marginTop: 8 }}>
              <span>“{qTok}” now literally carries a weighted blend of {top4.slice(0, 2).map((x) => `“${formatToken(tokens[x.idx].text)}”`).join(' and ')} inside its vector!</span>
            </div>
          </div>
        </div>
      </div>
    );
  }

  // STEP 5: All 4 Parallel Heads Stacked Vertically on the Same Sentence
  const baseTop = baseline.trace.greedyNextTokenId;
  const curTop = activeTrace.trace.greedyNextTokenId;
  return (
    <div className="draft-card">
      <div className="draft-head">
        <div>
          <div className="draft-kicker">Step 5 of 5 · Parallel Multi-Head Specialization</div>
          <h2 className="draft-title">
            All 4 Heads in Block {layer} Attending From “{qTok}” Simultaneously
          </h2>
        </div>
        {blockHeadBar}
      </div>

      <div className="heads-stack">
        {[0, 1, 2, 3].map((h) => {
          const row = active.attn.attnWeights[h][queryIdx];
          const off = isHeadDisabled(ablation, layer, h);
          let bestC = 0;
          for (let c = 1; c <= queryIdx; c++) if (row[c] > row[bestC]) bestC = c;
          const W = 720;
          const step = W / Math.max(1, T);
          const qX = (queryIdx + 0.5) * step;

          return (
            <div key={h} className={`head-lane ${off ? 'is-muted' : ''}`}>
              <div className="head-lane-meta">
                <span className="mono head-lane-id">Head {h}</span>
                <span className="head-lane-top mono">
                  {off
                    ? 'Muted (0)'
                    : `Top → “${formatToken(tokens[bestC].text)}” (${(row[bestC] * 100).toFixed(0)}%)`}
                </span>
                <button
                  type="button"
                  className={`mini-btn ${off ? 'is-warm' : ''}`}
                  onClick={() => onChangeAblation(toggleHeadDisabled(ablation, layer, h))}
                >
                  {off ? 'Unmute' : 'Mute'}
                </button>
              </div>

              <svg viewBox={`0 0 ${W} 58`} className="head-arc-svg">
                {!off &&
                  row.slice(0, queryIdx + 1).map((w, c) => {
                    if (w < 0.04) return null;
                    const kX = (c + 0.5) * step;
                    const midX = (qX + kX) / 2;
                    const lift = Math.min(48, 12 + Math.abs(qX - kX) * 0.14);
                    return (
                      <path
                        key={c}
                        d={`M ${qX} 52 Q ${midX} ${52 - lift} ${kX} 52`}
                        fill="none"
                        stroke={c === bestC ? '#d97706' : '#2563eb'}
                        strokeWidth={Math.max(1.2, w * 7)}
                        opacity={Math.min(0.95, 0.25 + w * 0.9)}
                      />
                    );
                  })}
                {tokens.map((_, c) => (
                  <circle
                    key={c}
                    cx={(c + 0.5) * step}
                    cy={52}
                    r={c === queryIdx ? 4 : 2.5}
                    fill={c === queryIdx ? '#1d4ed8' : '#94a3b8'}
                  />
                ))}
              </svg>
            </div>
          );
        })}
      </div>

      {/* Shared token axis directly beneath all 4 head lanes */}
      <div className="heads-token-axis">
        {tokens.map((t, i) => (
          <button
            key={`${t.start}-${i}`}
            type="button"
            className={`axis-tok mono ${i === queryIdx ? 'is-q' : ''}`}
            onClick={() => onSelectQuery(i)}
          >
            {formatToken(t.text)}
          </button>
        ))}
      </div>

      <div className="p2d-footnote mono">
        <span>
          Prediction: “{formatTokenExplicit(tokenizer.vocab[baseTop] ?? '')}” ({(baseline.trace.finalProbs[baseTop] * 100).toFixed(1)}%)
          {activeTrace !== baseline
            ? ` → “${formatTokenExplicit(tokenizer.vocab[curTop] ?? '')}” (${(activeTrace.trace.finalProbs[curTop] * 100).toFixed(1)}%)`
            : ' · Mute any head above to test redundancy live'}
        </span>
      </div>
    </div>
  );
}
