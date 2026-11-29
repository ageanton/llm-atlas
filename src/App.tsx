import { useEffect, useMemo, useRef, useState } from 'react';
import { EditorialReader } from './components/EditorialReader';
import { StageVisualsPart1 } from './components/StageVisualsPart1';
import { StageVisualsPart2 } from './components/StageVisualsPart2';
import { PRESET_PROMPTS } from './content/bookData';
import { getSection, PIPELINE_SECTIONS, type VisualId } from './content/sections';
import { TransformerEngineClient } from './engine/client';
import type {
  ActiveLayerTrace,
  EngineInitResult,
  EngineTraceResult,
} from './engine/types';
import { PcaCloudStage, type PcaHoverTooltip } from './scene/PcaCloudStage';
import {
  clampInt,
  hasActiveAblation,
  hasResidualAblation,
  stateFromUrl,
  stateToSearch,
  type BookState,
} from './state/bookState';
import {
  computeDotProductBreakdown,
  formatNum,
  formatToken,
  formatTokenExplicit,
  vectorL2Norm,
} from './utils/math';
import {
  computeVectorStats,
  computeWtePca3D,
  findCosineNeighbors,
  traceBpeMerges,
} from './utils/pass2Math';
import {
  computeSampledDistribution,
  countActiveNeurons,
  sampleFromDistribution,
  type TrainingReplayData,
} from './utils/pass3Math';

const PART1_IDS = new Set<VisualId>([
  'v1-chat-template',
  'v2-bpe-welder',
  'v3-input-tensors',
  'v4-embed-rope',
  'v5-residual-highway',
  'v6-norm-leveler',
  'v7-attn-gap',
  'v7-attn-qk',
  'v7-attn-mask',
  'v7-attn-value',
  'v7-attn-heads',
]);

export function App() {
  const pcaMountRef = useRef<HTMLDivElement | null>(null);
  const pcaStageRef = useRef<PcaCloudStage | null>(null);
  const clientRef = useRef<TransformerEngineClient | null>(null);

  const [state, setState] = useState<BookState>(() =>
    stateFromUrl(window.location.search)
  );
  const [draftPrompt, setDraftPrompt] = useState<string>(state.prompt);
  const [showPresets, setShowPresets] = useState<boolean>(false);
  const [readerWidth, setReaderWidth] = useState<number>(480);
  const [draggingSplit, setDraggingSplit] = useState<boolean>(false);

  const [initInfo, setInitInfo] = useState<EngineInitResult | null>(null);
  const [wteWeights, setWteWeights] = useState<Float32Array | null>(null);
  const [replay, setReplay] = useState<TrainingReplayData | null>(null);
  const [baseline, setBaseline] = useState<EngineTraceResult | null>(null);
  const [ablated, setAblated] = useState<EngineTraceResult | null>(null);

  const [pcaHover, setPcaHover] = useState<PcaHoverTooltip | null>(null);
  const [pcaFocusVocabId, setPcaFocusVocabId] = useState<number | null>(null);
  const [temperature, setTemperature] = useState<number>(0.8);
  const [topK, setTopK] = useState<number>(12);
  const [topP, setTopP] = useState<number>(0.9);
  const [copied, setCopied] = useState<boolean>(false);
  const [busy, setBusy] = useState<boolean>(false);
  const [error, setError] = useState<string | null>(null);

  const section = getSection(state.sectionId);
  const clampedViewIdx = clampInt(state.viewIndex, 0, Math.max(0, section.views.length - 1));
  const activeView = section.views[clampedViewIdx] ?? section.views[0];
  const isPca3D = activeView.visualId === 'v4-pca-3d';

  useEffect(() => {
    const nextSearch = stateToSearch(state);
    if (window.location.search !== nextSearch) {
      window.history.replaceState(null, '', `${window.location.pathname}${nextSearch}`);
    }
  }, [state]);

  useEffect(() => {
    if (!draggingSplit) return;
    const onMove = (e: PointerEvent) => {
      setReaderWidth(clampInt(e.clientX, 340, Math.min(680, window.innerWidth - 340)));
    };
    const onUp = () => setDraggingSplit(false);
    window.addEventListener('pointermove', onMove);
    window.addEventListener('pointerup', onUp);
    return () => {
      window.removeEventListener('pointermove', onMove);
      window.removeEventListener('pointerup', onUp);
    };
  }, [draggingSplit]);

  // Mount true Three.js 3D strictly when viewing Section 4's 3D PCA Embedding Cloud
  useEffect(() => {
    if (!isPca3D) {
      setPcaHover(null);
      return;
    }
    const el = pcaMountRef.current;
    if (!el) return;
    const stage = new PcaCloudStage(el, {
      onPickVocabId: (id) => setPcaFocusVocabId(id),
      onHover: (tip) => setPcaHover(tip),
    });
    pcaStageRef.current = stage;
    return () => {
      stage.dispose();
      pcaStageRef.current = null;
    };
  }, [isPca3D]);

  // Boot verified TypeScript engine
  useEffect(() => {
    const client = new TransformerEngineClient();
    clientRef.current = client;
    const modelBaseUrl = new URL(
      `${import.meta.env.BASE_URL}model/`,
      window.location.origin
    ).href;

    client
      .init(modelBaseUrl)
      .then((info) => {
        setInitInfo(info);
        return client.getTensor('wte.weight');
      })
      .then((wte) => setWteWeights(wte))
      .catch((err) => setError(err instanceof Error ? err.message : String(err)));

    fetch(`${modelBaseUrl}training_replay.json`)
      .then((res) => (res.ok ? res.json() : null))
      .then((data: TrainingReplayData | null) => {
        if (data) setReplay(data);
      })
      .catch(() => undefined);

    return () => {
      client.dispose();
      clientRef.current = null;
    };
  }, []);

  // Re-run forward pass & ablation counterfactual
  useEffect(() => {
    const client = clientRef.current;
    if (!client || !initInfo) return;
    let alive = true;
    setBusy(true);
    setError(null);

    const run = async () => {
      try {
        const baseRes = await client.trace(state.prompt);
        if (!alive) return;
        setBaseline(baseRes);
        if (hasActiveAblation(state.ablation)) {
          const ablRes = await client.trace(state.prompt, state.ablation);
          if (!alive) return;
          setAblated(ablRes);
        } else {
          setAblated(null);
        }
      } catch (err) {
        if (alive) setError(err instanceof Error ? err.message : String(err));
      } finally {
        if (alive) setBusy(false);
      }
    };

    void run();
    return () => {
      alive = false;
    };
  }, [initInfo, state.prompt, state.ablation]);

  const pcaCloud = useMemo(() => {
    if (!wteWeights || !initInfo) return null;
    return computeWtePca3D(
      wteWeights,
      initInfo.tokenizer.vocab,
      initInfo.manifest.config.d_model
    );
  }, [wteWeights, initInfo]);

  const bpeSteps = useMemo(() => {
    if (!initInfo) return [];
    return traceBpeMerges(state.prompt, initInfo.tokenizer);
  }, [initInfo, state.prompt]);

  const activeTrace = ablated ?? baseline;

  const { resolvedQueryIdx, resolvedKeyIdx } = useMemo(() => {
    if (!activeTrace) return { resolvedQueryIdx: 0, resolvedKeyIdx: 0 };
    const T = activeTrace.tokens.length;
    const q = clampInt(state.queryIdx ?? T - 1, 0, T - 1);
    if (state.keyIdx !== null) {
      return { resolvedQueryIdx: q, resolvedKeyIdx: clampInt(state.keyIdx, 0, q) };
    }
    const lt = activeTrace.trace.layers[state.layer];
    let bestK = Math.max(0, q - 1);
    if (!lt.skipped && q > 0) {
      const row = lt.attn.attnWeights[state.head][q];
      let bestW = -1;
      for (let c = 0; c < q; c++) {
        if (row[c] > bestW) {
          bestW = row[c];
          bestK = c;
        }
      }
    }
    return { resolvedQueryIdx: q, resolvedKeyIdx: bestK };
  }, [activeTrace, state.queryIdx, state.keyIdx, state.layer, state.head]);

  // Sync 3D PCA cloud whenever active
  useEffect(() => {
    if (!isPca3D || !pcaStageRef.current || !initInfo || !activeTrace) return;
    const focusId = pcaFocusVocabId ?? activeTrace.tokens[resolvedQueryIdx].id;
    pcaStageRef.current.update({
      cloud: pcaCloud,
      wteWeights,
      tokenizer: initInfo.tokenizer,
      dModel: initInfo.manifest.config.d_model,
      focusVocabId: focusId,
      promptVocabIds: activeTrace.tokens.map((t) => t.id),
    });
  }, [isPca3D, pcaCloud, wteWeights, initInfo, activeTrace, resolvedQueryIdx, pcaFocusVocabId]);

  // Keyboard shortcuts
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      const tag = (e.target as HTMLElement | null)?.tagName;
      if (tag === 'INPUT' || tag === 'TEXTAREA') return;
      if (e.key === 'ArrowRight') {
        setState((prev) => ({
          ...prev,
          sectionId: clampInt(prev.sectionId + 1, 1, PIPELINE_SECTIONS.length),
          viewIndex: 0,
        }));
      } else if (e.key === 'ArrowLeft') {
        setState((prev) => ({
          ...prev,
          sectionId: clampInt(prev.sectionId - 1, 1, PIPELINE_SECTIONS.length),
          viewIndex: 0,
        }));
      } else if (e.key === '1') {
        setState((prev) => ({ ...prev, edition: 'beginner' }));
      } else if (e.key === '2') {
        setState((prev) => ({ ...prev, edition: 'medium' }));
      } else if (e.key === '3') {
        setState((prev) => ({ ...prev, edition: 'advanced' }));
      } else if (e.key === 'Escape') {
        setState((prev) => ({ ...prev, lectureMode: false }));
      }
    };
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, []);

  const handleLoadPrompt = (text: string) => {
    setDraftPrompt(text);
    setPcaFocusVocabId(null);
    setShowPresets(false);
    setState((prev) => ({ ...prev, prompt: text, queryIdx: null, keyIdx: null }));
  };

  const handleStepAutoregressive = () => {
    if (!activeTrace || !initInfo) return;
    const dist = computeSampledDistribution(
      activeTrace.trace.finalLogits,
      temperature,
      topK,
      topP
    );
    const piece = initInfo.tokenizer.vocab[sampleFromDistribution(dist)] ?? '';
    if (!piece || piece === '<|eos|>') return;
    handleLoadPrompt(`${state.prompt}${piece}`);
  };

  const tokenThread = useMemo(() => {
    if (!activeTrace || !initInfo) return null;
    const tok = activeTrace.tokens[resolvedQueryIdx];
    const label = formatTokenExplicit(tok.text);
    const vocab = initInfo.tokenizer.vocab;
    const topId = activeTrace.trace.greedyNextTokenId;
    const topTok = formatTokenExplicit(vocab[topId] ?? '');
    const topPct = (activeTrace.trace.finalProbs[topId] * 100).toFixed(1);

    if (section.id <= 3) return `Tracing "${label}" → Token #${tok.id} at slot ${resolvedQueryIdx}`;
    if (section.id === 4) return `Tracing "${label}" → wte[#${tok.id}] + wpe[${resolvedQueryIdx}] ∈ ℝ¹²⁸`;
    if (section.id === 7) {
      const lt = activeTrace.trace.layers[state.layer];
      if (!lt.skipped) {
        const row = lt.attn.attnWeights[state.head][resolvedQueryIdx];
        let bestC = 0;
        for (let c = 1; c <= resolvedQueryIdx; c++) if (row[c] > row[bestC]) bestC = c;
        return `Tracing "${label}" (B${state.layer} H${state.head}) → pulls ${(row[bestC] * 100).toFixed(0)}% from "${formatTokenExplicit(activeTrace.tokens[bestC].text)}"`;
      }
    }
    if (section.id === 8) {
      const lt = activeTrace.trace.layers[state.layer];
      if (!lt.skipped) {
        return `Tracing "${label}" (Block ${state.layer} MLP) → ${countActiveNeurons(lt.mlp.hidden[resolvedQueryIdx], 0.05)} / 512 GELU neurons active`;
      }
    }
    return `Live model output → "${topTok}" (${topPct}%)`;
  }, [activeTrace, initInfo, resolvedQueryIdx, section.id, state.layer, state.head]);

  const liveRows = useMemo(() => {
    if (!activeTrace || !baseline || !initInfo) return [];
    const { tokens, trace } = activeTrace;
    const vocab = initInfo.tokenizer.vocab;
    const qTokObj = tokens[resolvedQueryIdx];
    const qTok = formatTokenExplicit(qTokObj.text);
    const kTok = formatTokenExplicit(tokens[resolvedKeyIdx].text);
    const topId = trace.greedyNextTokenId;

    if (section.id <= 3) {
      return [
        { label: 'Input length', value: `${state.prompt.length} chars → ${tokens.length} / 64 BPE tokens` },
        { label: 'Selected token', value: `"${qTok}" (#${qTokObj.id}, slot ${resolvedQueryIdx})` },
      ];
    }
    if (section.id === 4) {
      const focusId = pcaFocusVocabId ?? qTokObj.id;
      const nbs = wteWeights
        ? findCosineNeighbors(wteWeights, vocab, initInfo.manifest.config.d_model, focusId, 3)
        : [];
      const st = computeVectorStats(trace.tokEmb[resolvedQueryIdx]);
      return [
        { label: 'Embedding norm', value: `||wte[#${qTokObj.id}]|| = ${formatNum(st.l2Norm, 3)}` },
        ...(nbs.length > 0
          ? [{ label: `Nearest to "${formatToken(vocab[focusId] ?? '')}"`, value: nbs.map((n) => `"${formatToken(n.text)}" ${n.cosine.toFixed(2)}`).join(', ') }]
          : []),
      ];
    }
    if (section.id === 5 || section.id === 6) {
      return [
        { label: 'Residual highway', value: hasResidualAblation(state.ablation) ? 'Severed (skip off)' : 'Intact (x + Δ)' },
        { label: 'Top prediction', value: `"${formatTokenExplicit(vocab[topId] ?? '')}" (${(trace.finalProbs[topId] * 100).toFixed(1)}%)` },
      ];
    }
    if (section.id === 7) {
      const lt = trace.layers[state.layer];
      if (lt.skipped) return [{ label: `Block ${state.layer}`, value: 'Disabled by ablation' }];
      const active: ActiveLayerTrace = lt;
      const bd = computeDotProductBreakdown(
        active.attn.q[state.head][resolvedQueryIdx],
        active.attn.k[state.head][resolvedKeyIdx]
      );
      return [
        { label: `B${state.layer} H${state.head} pair`, value: `Q("${qTok}") · K("${kTok}") ÷ √32 = ${formatNum(bd.scaledScore, 3)}` },
        { label: 'Row Softmax sum', value: `${active.attn.attnWeights[state.head][resolvedQueryIdx].reduce((a, b) => a + b, 0).toFixed(6)}` },
      ];
    }
    if (section.id === 8) {
      const lt = trace.layers[state.layer];
      if (lt.skipped) return [{ label: `Block ${state.layer}`, value: 'Disabled' }];
      return [
        { label: `Block ${state.layer} sparsity`, value: `${countActiveNeurons(lt.mlp.hidden[resolvedQueryIdx], 0.05)} / 512 neurons active` },
        { label: 'MLP update norm', value: `||Δ_mlp|| = ${formatNum(vectorL2Norm(lt.mlp.output[resolvedQueryIdx]), 2)}` },
      ];
    }
    return [
      { label: 'Top logit', value: `"${formatTokenExplicit(vocab[topId] ?? '')}" z=${formatNum(trace.finalLogits[topId], 2)} (${(trace.finalProbs[topId] * 100).toFixed(1)}%)` },
      { label: 'Prompt loss', value: trace.inputLoss !== null ? `${trace.inputLoss.toFixed(3)} (PPL ${Math.exp(trace.inputLoss).toFixed(2)})` : '—' },
    ];
  }, [activeTrace, baseline, initInfo, section.id, state.prompt, state.layer, state.head, state.ablation, resolvedQueryIdx, resolvedKeyIdx, pcaFocusVocabId, wteWeights]);

  const copyLink = async () => {
    try {
      await navigator.clipboard.writeText(window.location.href);
      setCopied(true);
      setTimeout(() => setCopied(false), 1600);
    } catch {
      setCopied(false);
    }
  };

  return (
    <div className="book-app">
      <header className="topbar">
        <button
          type="button"
          className="brand-btn"
          onClick={() => setState((prev) => ({ ...prev, sectionId: 1, viewIndex: 0 }))}
        >
          LLM Atlas
        </button>

        <form
          className="prompt-wrap"
          onSubmit={(e) => {
            e.preventDefault();
            if (!draftPrompt.trim()) return;
            handleLoadPrompt(draftPrompt);
          }}
        >
          <input
            className="prompt-input"
            value={draftPrompt}
            onChange={(e) => setDraftPrompt(e.target.value)}
            placeholder="Type any sentence to run through the live 862k-parameter model…"
            aria-label="Prompt sentence"
          />
          <button type="button" className="mini-btn" onClick={() => setShowPresets((v) => !v)}>
            Examples
          </button>
          <button type="submit" className="primary-btn" disabled={busy || !initInfo}>
            {busy ? '…' : 'Run'}
          </button>

          {showPresets && (
            <div className="preset-menu" role="menu">
              {PRESET_PROMPTS.map((p) => (
                <button key={p.id} type="button" className="preset-item" onClick={() => handleLoadPrompt(p.text)}>
                  <span className="preset-item-label">{p.label}</span>
                  <span className="preset-item-text">{p.text}</span>
                </button>
              ))}
            </div>
          )}
        </form>

        <div className="topbar-right">
          <button
            type="button"
            className={`mini-btn ${state.lectureMode ? 'is-active' : ''}`}
            onClick={() => setState((prev) => ({ ...prev, lectureMode: !prev.lectureMode }))}
          >
            {state.lectureMode ? 'Exit Lecture' : 'Lecture Mode'}
          </button>
          <button type="button" className="mini-btn" onClick={() => void copyLink()}>
            {copied ? 'Copied' : 'Share'}
          </button>
        </div>
      </header>

      <div className="workspace">
        {!state.lectureMode && (
          <>
            <div style={{ width: readerWidth, display: 'flex', minHeight: 0 }}>
              <EditorialReader
                section={section}
                edition={state.edition}
                tokenThread={tokenThread}
                liveRows={liveRows}
                onSelectSection={(sectionId) =>
                  setState((prev) => ({ ...prev, sectionId, viewIndex: 0 }))
                }
                onChangeEdition={(edition) =>
                  setState((prev) => ({ ...prev, edition }))
                }
              />
            </div>
            <div
              className={`split-handle ${draggingSplit ? 'is-dragging' : ''}`}
              role="separator"
              aria-orientation="vertical"
              aria-label="Resize reading pane"
              onPointerDown={() => setDraggingSplit(true)}
            />
          </>
        )}

        <section className="stage-pane" aria-label="Interactive Visual Stage">
          <div className="stage-viewport">
            {isPca3D ? (
              <>
                <div ref={pcaMountRef} className="canvas-mount" />
                {pcaHover && (
                  <div className="stage-tooltip mono" style={{ left: pcaHover.x, top: pcaHover.y }}>
                    <div className="stage-tooltip-title">{pcaHover.title}</div>
                    <div>{pcaHover.detail}</div>
                  </div>
                )}
              </>
            ) : (
              activeTrace &&
              baseline &&
              initInfo && (
                <div className="draft-scroll-canvas">
                  <div className="draft-container">
                    {PART1_IDS.has(activeView.visualId) ? (
                      <StageVisualsPart1
                        visualId={activeView.visualId}
                        prompt={state.prompt}
                        layer={state.layer}
                        head={state.head}
                        queryIdx={resolvedQueryIdx}
                        keyIdx={resolvedKeyIdx}
                        ablation={state.ablation}
                        baseline={baseline}
                        activeTrace={activeTrace}
                        tokenizer={initInfo.tokenizer}
                        bpeSteps={bpeSteps}
                        onSelectQuery={(idx) =>
                          setState((prev) => ({ ...prev, queryIdx: idx, keyIdx: null }))
                        }
                        onSelectKey={(idx) =>
                          setState((prev) => ({ ...prev, keyIdx: idx }))
                        }
                        onSelectLayer={(layer) => setState((prev) => ({ ...prev, layer }))}
                        onSelectHead={(head) => setState((prev) => ({ ...prev, head }))}
                        onChangeAblation={(ablation) =>
                          setState((prev) => ({ ...prev, ablation }))
                        }
                      />
                    ) : (
                      <StageVisualsPart2
                        visualId={activeView.visualId}
                        layer={state.layer}
                        queryIdx={resolvedQueryIdx}
                        ablation={state.ablation}
                        baseline={baseline}
                        activeTrace={activeTrace}
                        tokenizer={initInfo.tokenizer}
                        wteWeights={wteWeights}
                        replay={replay}
                        temperature={temperature}
                        topK={topK}
                        topP={topP}
                        busy={busy}
                        onSelectQuery={(idx) =>
                          setState((prev) => ({ ...prev, queryIdx: idx, keyIdx: null }))
                        }
                        onSelectLayer={(layer) => setState((prev) => ({ ...prev, layer }))}
                        onChangeAblation={(ablation) =>
                          setState((prev) => ({ ...prev, ablation }))
                        }
                        onChangeSampling={(patch) => {
                          if (patch.temperature !== undefined) setTemperature(patch.temperature);
                          if (patch.topK !== undefined) setTopK(patch.topK);
                          if (patch.topP !== undefined) setTopP(patch.topP);
                        }}
                        onStepAutoregressive={handleStepAutoregressive}
                        onLoadPrompt={handleLoadPrompt}
                      />
                    )}
                  </div>
                </div>
              )
            )}

            {state.lectureMode && (
              <div className="presenter-bar">
                <span className="mono trigger-num">
                  {String(section.id).padStart(2, '0')}/17
                </span>
                <span className="presenter-title">{section.shortTitle}</span>
                <button
                  type="button"
                  className="mini-btn"
                  disabled={section.id <= 1}
                  onClick={() =>
                    setState((prev) => ({
                      ...prev,
                      sectionId: clampInt(prev.sectionId - 1, 1, 17),
                      viewIndex: 0,
                    }))
                  }
                >
                  ←
                </button>
                <button
                  type="button"
                  className="mini-btn"
                  disabled={section.id >= 17}
                  onClick={() =>
                    setState((prev) => ({
                      ...prev,
                      sectionId: clampInt(prev.sectionId + 1, 1, 17),
                      viewIndex: 0,
                    }))
                  }
                >
                  →
                </button>
                <button
                  type="button"
                  className="mini-btn"
                  onClick={() => setState((prev) => ({ ...prev, lectureMode: false }))}
                >
                  Show Book
                </button>
              </div>
            )}

            {!initInfo && !error && (
              <div className="loading-pill">Loading 862,464 real trained parameters…</div>
            )}
            {error && <div className="error-toast">{error}</div>}
          </div>

          <div className="stage-dock">
            <div className="dock-row">
              <div className="dock-group">
                {section.views.length > 1 ? (
                  <div className="view-tabs" role="tablist" aria-label="Visual modes">
                    {section.views.map((v, idx) => (
                      <button
                        key={v.id}
                        type="button"
                        role="tab"
                        aria-selected={idx === clampedViewIdx}
                        className={`view-tab ${idx === clampedViewIdx ? 'is-active' : ''}`}
                        onClick={() => setState((prev) => ({ ...prev, viewIndex: idx }))}
                      >
                        {v.label}
                      </button>
                    ))}
                  </div>
                ) : (
                  <span className="dock-label mono">{activeView.label}</span>
                )}

                {isPca3D && pcaFocusVocabId !== null && initInfo && (
                  <button type="button" className="mini-btn is-active" onClick={() => setPcaFocusVocabId(null)}>
                    Focus: “{formatToken(initInfo.tokenizer.vocab[pcaFocusVocabId] ?? '')}” ×
                  </button>
                )}
              </div>

              <div className="dock-group">
                {hasActiveAblation(state.ablation) && (
                  <button type="button" className="mini-btn is-warm" onClick={() => setState((prev) => ({ ...prev, ablation: {} }))}>
                    Reset Ablation
                  </button>
                )}
                {isPca3D && (
                  <button type="button" className="mini-btn" onClick={() => pcaStageRef.current?.resetCamera()}>
                    Reset 3D Camera
                  </button>
                )}
              </div>
            </div>

            {isPca3D && activeTrace && (
              <div className="dock-tokens">
                <span className="dock-label">Spotlight token in 3D cloud:</span>
                {activeTrace.tokens.map((tok, idx) => (
                  <button
                    key={`${tok.start}-${idx}`}
                    type="button"
                    className={`tok-btn mono ${pcaFocusVocabId === null && idx === resolvedQueryIdx ? 'is-query' : ''}`}
                    onClick={() => {
                      setPcaFocusVocabId(null);
                      setState((prev) => ({ ...prev, queryIdx: idx }));
                    }}
                  >
                    {formatToken(tok.text)}
                  </button>
                ))}
              </div>
            )}
          </div>
        </section>
      </div>
    </div>
  );
}
