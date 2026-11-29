import { useMemo, useState } from 'react';
import type { RuntimeLabId } from '../content/sections';
import type { EngineTraceResult, TokenizerData } from '../engine/types';
import { formatNum, formatTokenExplicit } from '../utils/math';

interface RuntimeLabs2DProps {
  labId: RuntimeLabId;
  prompt: string;
  traceRes: EngineTraceResult;
  tokenizer: TokenizerData;
  temperature: number;
  onChangeTemperature: (t: number) => void;
}

export function RuntimeLabs2D(props: RuntimeLabs2DProps) {
  return (
    <div className="p2d-overlay" role="region" aria-label="Interactive Runtime Lab">
      <div className="p2d-inner">
        {props.labId === 'chat-template' && (
          <ChatTemplateLab prompt={props.prompt} tokenCount={props.traceRes.tokens.length} />
        )}
        {props.labId === 'input-tensors' && (
          <InputTensorsLab traceRes={props.traceRes} />
        )}
        {props.labId === 'logit-processors' && (
          <LogitProcessorsLab
            traceRes={props.traceRes}
            tokenizer={props.tokenizer}
            temperature={props.temperature}
            onChangeTemperature={props.onChangeTemperature}
          />
        )}
        {props.labId === 'detokenizer-buffer' && <DetokenizerBufferLab />}
      </div>
    </div>
  );
}

/* 1. SECTION 1: LIVE CHAT TEMPLATE SERIALIZER */
function ChatTemplateLab({
  prompt,
  tokenCount,
}: {
  prompt: string;
  tokenCount: number;
}) {
  const [sysPrompt, setSysPrompt] = useState('You are a clear, concise science tutor.');
  const [includeHistory, setIncludeHistory] = useState(false);

  return (
    <div className="p2d-card">
      <div className="p2d-header">
        <div>
          <div className="p2d-kicker">Runtime Serialization</div>
          <h2 className="p2d-title">How a Chat Template Wraps Your Prompt</h2>
        </div>
        <button
          type="button"
          className={`mini-btn ${includeHistory ? 'is-active' : ''}`}
          onClick={() => setIncludeHistory((v) => !v)}
        >
          {includeHistory ? 'Hide Prior Turn' : '+ Add Prior Turn'}
        </button>
      </div>

      <label className="rt-field">
        <span className="rt-label">System Instruction (invisible to end users in most apps)</span>
        <input
          className="rt-input"
          value={sysPrompt}
          onChange={(e) => setSysPrompt(e.target.value)}
        />
      </label>

      <div className="rt-stream-box mono">
        <span className="ctrl-tok">&lt;|system|&gt;</span> {sysPrompt}{' '}
        <span className="ctrl-tok">&lt;|eot|&gt;</span>
        {'\n'}
        {includeHistory && (
          <>
            <span className="ctrl-tok">&lt;|user|&gt;</span> Hi! <span className="ctrl-tok">&lt;|eot|&gt;</span>
            {'\n'}
            <span className="ctrl-tok">&lt;|assistant|&gt;</span> Hello! What would you like to explore?{' '}
            <span className="ctrl-tok">&lt;|eot|&gt;</span>
            {'\n'}
          </>
        )}
        <span className="ctrl-tok">&lt;|user|&gt;</span>{' '}
        <span className="rt-user-text">{prompt}</span>{' '}
        <span className="ctrl-tok">&lt;|eot|&gt;</span>
        {'\n'}
        <span className="ctrl-tok is-cliff">&lt;|assistant|&gt;</span>{' '}
        <span className="rt-cursor">▍ model predicts next token right here</span>
      </div>

      <div className="p2d-footnote">
        <span>Highlighted tags are reserved control token IDs outside normal BPE merges.</span>
        <span>Your raw prompt currently slices into {tokenCount} BPE tokens.</span>
      </div>
    </div>
  );
}

/* 2. SECTION 3: LIVE INPUT TENSORS (TOKEN IDS, POSITION IDS, ATTENTION MASK) */
function InputTensorsLab({ traceRes }: { traceRes: EngineTraceResult }) {
  const [showPad, setShowPad] = useState(true);
  const tokens = traceRes.tokens;
  const padCount = showPad ? 4 : 0;

  return (
    <div className="p2d-card">
      <div className="p2d-header">
        <div>
          <div className="p2d-kicker">Aligned Input Tensors Entering Embeddings</div>
          <h2 className="p2d-title">
            Shape [1, {tokens.length + padCount}] ({tokens.length} real + {padCount} pad)
          </h2>
        </div>
        <button
          type="button"
          className={`mini-btn ${showPad ? 'is-active' : ''}`}
          onClick={() => setShowPad((v) => !v)}
        >
          {showPad ? 'Remove Batch Padding' : 'Simulate Batch Padding (+4)'}
        </button>
      </div>

      <div className="rt-table-scroll">
        <table className="rt-tensor-table mono">
          <tbody>
            <tr>
              <th>Token Text</th>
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
                <td key={`mk-${i}`} className="is-mask-on">1</td>
              ))}
              {Array.from({ length: padCount }).map((_, i) => (
                <td key={`pm-${i}`} className="is-mask-off">0</td>
              ))}
            </tr>
          </tbody>
        </table>
      </div>

      <div className="p2d-footnote">
        <span>Mask = 1 lets attention read that slot; Mask = 0 forces −∞ in attention so batch padding never leaks into real tokens.</span>
      </div>
    </div>
  );
}

/* 3. SECTION 11: LIVE LOGIT PROCESSORS ON REAL 512 LOGITS */
function LogitProcessorsLab({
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
      if (repPenalty > 1.0 && seen.has(id)) {
        val = val >= 0 ? val / repPenalty : val * repPenalty;
      }
      if (alphaOnly) {
        const piece = tokenizer.vocab[id] ?? '';
        if (!/^ ?[A-Za-z]+$/.test(piece)) val = -1e9;
      }
      return val;
    });

    const toProbs = (arr: number[], t: number) => {
      let maxV = -Infinity;
      for (const v of arr) if (v / t > maxV) maxV = v / t;
      const exps = arr.map((v) => (v < -1e8 ? 0 : Math.exp(v / t - maxV)));
      const sum = exps.reduce((a, b) => a + b, 0) || 1;
      return exps.map((e) => e / sum);
    };

    const baseP = toProbs(raw, 1.0);
    const procP = toProbs(processed, tau);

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
    <div className="p2d-card">
      <div className="p2d-header">
        <div>
          <div className="p2d-kicker">Live Transformation of Real 512 Logits</div>
          <h2 className="p2d-title">Logit Processors & Temperature Scaling</h2>
        </div>
        <button
          type="button"
          className={`mini-btn ${alphaOnly ? 'is-active' : ''}`}
          onClick={() => setAlphaOnly((v) => !v)}
        >
          {alphaOnly ? 'Grammar Mask: Letters Only (ON)' : 'Test Grammar Mask (−∞ non-words)'}
        </button>
      </div>

      <div className="circuit-sliders">
        <label className="circuit-slider-item mono">
          <span>Repetition Penalty: <strong>{repPenalty.toFixed(2)}×</strong> (dampens prompt tokens)</span>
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
            <th>Raw z</th>
            <th>Processed z</th>
            <th>Base P</th>
            <th>After Softmax(z/τ)</th>
          </tr>
        </thead>
        <tbody>
          {rows.map((r) => {
            const masked = r.procZ < -1e8;
            return (
              <tr key={r.id} className={masked ? 'is-pad' : ''}>
                <td>
                  {r.text} {r.inPrompt && <span className="rt-seen-tag">seen</span>}
                </td>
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

/* 4. SECTION 14: BYTE-LEVEL DETOKENIZER & UTF-8 OUTPUT BUFFER */
interface StreamSpecimen {
  id: string;
  label: string;
  chunks: { tokenLabel: string; bytes: string; rawNoBuffer: string; bufferedEmit: string; held: string }[];
}

const STREAM_SPECIMENS: StreamSpecimen[] = [
  {
    id: 'emoji',
    label: 'Rocket Emoji (🚀)',
    chunks: [
      { tokenLabel: 'Token #8421', bytes: 'F0 9F', rawNoBuffer: '\uFFFD\uFFFD', bufferedEmit: '', held: 'F0 9F (waiting for 2 bytes)' },
      { tokenLabel: 'Token #1904', bytes: '9A 80', rawNoBuffer: '\uFFFD\uFFFD', bufferedEmit: '🚀', held: 'empty' },
      { tokenLabel: 'Token #312', bytes: '20 6C 61 75 6E 63 68', rawNoBuffer: ' launch', bufferedEmit: ' launch', held: 'empty' },
    ],
  },
  {
    id: 'tamil',
    label: 'Tamil Script (தமிழ்)',
    chunks: [
      { tokenLabel: 'Token #4102', bytes: 'E0 AE', rawNoBuffer: '\uFFFD\uFFFD', bufferedEmit: '', held: 'E0 AE (2 of 3 bytes)' },
      { tokenLabel: 'Token #9821', bytes: 'A4', rawNoBuffer: '\uFFFD', bufferedEmit: 'த', held: 'empty' },
      { tokenLabel: 'Token #6330', bytes: 'E0 AE AE E0 AE BF', rawNoBuffer: 'மி', bufferedEmit: 'மி', held: 'empty' },
      { tokenLabel: 'Token #7105', bytes: 'E0 AE B4 E0 AF 8D', rawNoBuffer: 'ழ்', bufferedEmit: 'ழ்', held: 'empty' },
    ],
  },
  {
    id: 'md',
    label: 'Markdown Bold (**Max**)',
    chunks: [
      { tokenLabel: 'Token #120', bytes: '2A', rawNoBuffer: '*', bufferedEmit: '', held: '"*" (possible bold marker)' },
      { tokenLabel: 'Token #120', bytes: '2A', rawNoBuffer: '*', bufferedEmit: '**', held: 'empty' },
      { tokenLabel: 'Token #277', bytes: '4D 61 78', rawNoBuffer: 'Max', bufferedEmit: 'Max', held: 'empty' },
      { tokenLabel: 'Token #418', bytes: '2A 2A', rawNoBuffer: '**', bufferedEmit: '** → bold rendered', held: 'empty' },
    ],
  },
];

function DetokenizerBufferLab() {
  const [specIdx, setSpecIdx] = useState(0);
  const [step, setStep] = useState(1);
  const [useBuffer, setUseBuffer] = useState(true);

  const spec = STREAM_SPECIMENS[specIdx];
  const clamped = Math.min(step, spec.chunks.length);
  const activeSlice = spec.chunks.slice(0, clamped);
  const curChunk = activeSlice[activeSlice.length - 1];
  const rendered = activeSlice.map((c) => (useBuffer ? c.bufferedEmit : c.rawNoBuffer)).join('');

  return (
    <div className="p2d-card">
      <div className="p2d-header">
        <div>
          <div className="p2d-kicker">Streaming Byte Assembly</div>
          <h2 className="p2d-title">Why Detokenizers Need an Output Buffer</h2>
        </div>
        <div className="p2d-controls">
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

      <div className="p2d-controls">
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
          {useBuffer ? 'Output Buffer: ON (Clean UTF-8)' : 'Output Buffer: OFF (Raw Broken Bytes!)'}
        </button>
      </div>

      <div className="rt-buf-grid mono">
        <div className="rt-buf-cell">
          <div className="rt-label">1. Incoming Token & Bytes</div>
          <div><strong>{curChunk.tokenLabel}</strong> → [{curChunk.bytes}]</div>
        </div>
        <div className="rt-buf-cell">
          <div className="rt-label">2. Output Buffer State</div>
          <div>{useBuffer ? curChunk.held : 'Bypassed — flushing raw bytes immediately!'}</div>
        </div>
        <div className="rt-buf-cell is-screen">
          <div className="rt-label">3. Text Renderer (User Screen)</div>
          <div className="rt-screen-text">{rendered || '(waiting cleanly for full character...)'}</div>
        </div>
      </div>
    </div>
  );
}
