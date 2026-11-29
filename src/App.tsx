import { useEffect, useMemo, useRef, useState } from 'react';
import { EditorialReader } from './components/EditorialReader';
import { Precision2DStage } from './components/Precision2DStage';
import { RuntimeLabs2D } from './components/RuntimeLabs2D';
import { PRESET_PROMPTS, type SceneBeatId } from './content/bookData';
import { getSection, PIPELINE_SECTIONS } from './content/sections';
import { TransformerEngineClient } from './engine/client';
import type {
  ActiveLayerTrace,
  EngineInitResult,
  EngineTraceResult,
} from './engine/types';
import { TextbookStage, type HoverTooltip } from './scene/TextbookStage';
import {
  clampInt,
  hasActiveAblation,
  hasResidualAblation,
  isFinalLnDisabled,
  isHeadDisabled,
  stateFromUrl,
  stateToSearch,
  toggleAllResiduals,
  toggleAttnBlock,
  toggleFinalLn,
  toggleHeadDisabled,
  toggleLayerDisabled,
  toggleMlpBlock,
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
  computeManualWeightLandscape,
  computePerTokenLoss,
  computeSampledDistribution,
  countActiveNeurons,
  geluTanh,
  sampleFromDistribution,
  SCALE_STOPS,
  type TrainingReplayData,
} from './utils/pass3Math';

const TOKEN_INTERACTIVE_BEATS = new Set<SceneBeatId>([
  'ch1-1-extremes',
  'ch1-3-spaces-blindspot',
  'ch1-4-token-ids',
  'ch1-5-context-window',
  'ch2-1-wte-lookup',
  'ch2-2-pca-cloud',
  'ch2-4-wpe-add',
  'ch3-3-layernorm',
  'ch3-4-rmsnorm',
  'attn-1-problem',
  'attn-2-dot-product',
  'attn-3-scan-row',
  'attn-4-mask-softmax',
  'attn-5-value-mixer',
  'attn-6-multihead-full',
  'ch5-2-expansion',
  'ch5-3-gelu',
  'ch5-4-wdown',
  'ch5-5-swiglu-moe',
]);

export function App() {
  const mountRef = useRef<HTMLDivElement | null>(null);
  const stageRef = useRef<TextbookStage | null>(null);
  const clientRef = useRef<TransformerEngineClient | null>(null);

  const [state, setState] = useState<BookState>(() =>
    stateFromUrl(window.location.search)
  );
  const [draftPrompt, setDraftPrompt] = useState<string>(state.prompt);
  const [showPresets, setShowPresets] = useState<boolean>(false);
  const [readerWidth, setReaderWidth] = useState<number>(490);
  const [draggingSplit, setDraggingSplit] = useState<boolean>(false);

  const [initInfo, setInitInfo] = useState<EngineInitResult | null>(null);
  const [wteWeights, setWteWeights] = useState<Float32Array | null>(null);
  const [replay, setReplay] = useState<TrainingReplayData | null>(null);
  const [baseline, setBaseline] = useState<EngineTraceResult | null>(null);
  const [ablated, setAblated] = useState<EngineTraceResult | null>(null);

  // Stage lab states
  const [hoverTip, setHoverTip] = useState<HoverTooltip | null>(null);
  const [pcaFocusVocabId, setPcaFocusVocabId] = useState<number | null>(null);
  const [dotSweepDim, setDotSweepDim] = useState<number>(32);
  const [dotPlaying, setDotPlaying] = useState<boolean>(false);
  const [brokenZeroMask, setBrokenZeroMask] = useState<boolean>(false);
  const [mixProgress, setMixProgress] = useState<number>(1);
  const [mixPlaying, setMixPlaying] = useState<boolean>(false);
  const [bpeStepIdx, setBpeStepIdx] = useState<number>(0);
  const [bpePlaying, setBpePlaying] = useState<boolean>(false);
  const [ropeSlotA, setRopeSlotA] = useState<number>(2);
  const [ropeSlotB, setRopeSlotB] = useState<number>(5);
  const [geluProbeX, setGeluProbeX] = useState<number>(1.2);
  const [temperature, setTemperature] = useState<number>(0.8);
  const [topK, setTopK] = useState<number>(12);
  const [topP, setTopP] = useState<number>(0.9);
  const [sampleBurst, setSampleBurst] = useState<string[]>([]);
  const [weightDelta, setWeightDelta] = useState<number>(0);
  const [replayIdx, setReplayIdx] = useState<number>(0);
  const [scaleIdx, setScaleIdx] = useState<number>(0);
  const [copied, setCopied] = useState<boolean>(false);
  const [busy, setBusy] = useState<boolean>(false);
  const [error, setError] = useState<string | null>(null);

  const section = getSection(state.sectionId);
  const clampedViewIdx = clampInt(state.viewIndex, 0, Math.max(0, section.views.length - 1));
  const activeView = section.views[clampedViewIdx] ?? section.views[0];
  const activeSceneBeat: SceneBeatId = activeView.sceneBeat ?? 'ch1-1-extremes';
  const isOverlay2D = activeView.kind !== '3d';

  // Sync URL
  useEffect(() => {
    const nextSearch = stateToSearch(state);
    if (window.location.search !== nextSearch) {
      window.history.replaceState(null, '', `${window.location.pathname}${nextSearch}`);
    }
  }, [state]);

  // Draggable split-pane handler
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

  // Reset view-local animations on switch
  useEffect(() => {
    setHoverTip(null);
    setBpePlaying(false);
    setMixPlaying(false);
    setMixProgress(1);
    if (activeSceneBeat !== 'attn-2-dot-product') {
      setDotPlaying(false);
      setDotSweepDim(32);
    }
    if (activeSceneBeat !== 'attn-4-mask-softmax') {
      setBrokenZeroMask(false);
    }
  }, [activeSceneBeat, activeView.id]);

  // Timers for kinetic animations
  useEffect(() => {
    if (!dotPlaying) return;
    const timer = window.setInterval(() => {
      setDotSweepDim((d) => {
        if (d >= 32) {
          setDotPlaying(false);
          return 32;
        }
        return d + 1;
      });
    }, 110);
    return () => window.clearInterval(timer);
  }, [dotPlaying]);

  useEffect(() => {
    if (!mixPlaying) return;
    const timer = window.setInterval(() => {
      setMixProgress((p) => {
        const next = Math.min(1, p + 0.04);
        if (next >= 1) setMixPlaying(false);
        return next;
      });
    }, 45);
    return () => window.clearInterval(timer);
  }, [mixPlaying]);

  // Mount Three.js stage once (ResizeObserver handles Lecture Mode & split drag automatically)
  useEffect(() => {
    const el = mountRef.current;
    if (!el) return;
    const stage = new TextbookStage(el, {
      onPickToken: (idx) => {
        setPcaFocusVocabId(null);
        setState((prev) => {
          if (prev.sectionId === 7 && prev.viewIndex === 1) {
            return { ...prev, keyIdx: idx };
          }
          return { ...prev, queryIdx: idx };
        });
      },
      onPickHead: (head) => setState((prev) => ({ ...prev, head })),
      onPickVocabToken: (vocabId) => setPcaFocusVocabId(vocabId),
      onHoverInfo: (tip) => setHoverTip(tip),
    });
    stageRef.current = stage;
    return () => {
      stage.dispose();
      stageRef.current = null;
    };
  }, []);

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

  // Run forward pass & live ablation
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

  useEffect(() => {
    if (!bpePlaying) return;
    const maxS = Math.max(0, bpeSteps.length - 1);
    const timer = window.setInterval(() => {
      setBpeStepIdx((s) => {
        if (s >= maxS) {
          setBpePlaying(false);
          return maxS;
        }
        return s + 1;
      });
    }, 380);
    return () => window.clearInterval(timer);
  }, [bpePlaying, bpeSteps.length]);

  const safeBpeStep = clampInt(bpeStepIdx, 0, Math.max(0, bpeSteps.length - 1));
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

  // Sync 3D stage
  useEffect(() => {
    if (!stageRef.current || !activeTrace || !baseline || !initInfo) return;
    stageRef.current.update({
      beat: activeSceneBeat,
      layer: state.layer,
      head: state.head,
      queryIdx: resolvedQueryIdx,
      keyIdx: resolvedKeyIdx,
      showPreSoftmax: state.showPreSoftmax,
      ablation: state.ablation,
      traceRes: activeTrace,
      baselineRes: baseline,
      tokenizer: initInfo.tokenizer,
      wteWeights,
      pcaCloud,
      pcaFocusVocabId,
      dotSweepDim,
      brokenZeroMask,
      mixProgress,
      bpeSteps,
      bpeStepIdx: safeBpeStep,
      ropeSlotA,
      ropeSlotB,
      replay,
      geluProbeX,
      temperature,
      topK,
      topP,
      weightDelta,
      replayIdx,
      scaleIdx,
    });
  }, [
    activeTrace,
    baseline,
    initInfo,
    activeSceneBeat,
    state.layer,
    state.head,
    resolvedQueryIdx,
    resolvedKeyIdx,
    state.showPreSoftmax,
    state.ablation,
    wteWeights,
    pcaCloud,
    pcaFocusVocabId,
    dotSweepDim,
    brokenZeroMask,
    mixProgress,
    bpeSteps,
    safeBpeStep,
    ropeSlotA,
    ropeSlotB,
    replay,
    geluProbeX,
    temperature,
    topK,
    topP,
    weightDelta,
    replayIdx,
    scaleIdx,
  ]);

  // Keyboard shortcuts: Left/Right step sections, 1/2/3 switch editions, Esc exits Lecture Mode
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

  // Single-line "Trace One Word" continuity anchor
  const tokenThread = useMemo(() => {
    if (!activeTrace || !initInfo) return null;
    const tok = activeTrace.tokens[resolvedQueryIdx];
    const label = formatTokenExplicit(tok.text);
    const vocab = initInfo.tokenizer.vocab;
    const topId = activeTrace.trace.greedyNextTokenId;
    const topTok = formatTokenExplicit(vocab[topId] ?? '');
    const topPct = (activeTrace.trace.finalProbs[topId] * 100).toFixed(1);

    if (section.id <= 3) return `Tracing "${label}" → Token #${tok.id} at slot ${resolvedQueryIdx}`;
    if (section.id === 4) {
      return `Tracing "${label}" → wte[#${tok.id}] + wpe[${resolvedQueryIdx}] ∈ ℝ¹²⁸`;
    }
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
        const n = countActiveNeurons(lt.mlp.hidden[resolvedQueryIdx], 0.05);
        return `Tracing "${label}" (Block ${state.layer} MLP) → ${n} / 512 GELU neurons fire`;
      }
    }
    return `Live output after 4 blocks → "${topTok}" (${topPct}%)`;
  }, [activeTrace, initInfo, resolvedQueryIdx, section.id, state.layer, state.head]);

  // Clean key-value live measurements for the editorial reader
  const liveRows = useMemo(() => {
    if (!activeTrace || !baseline || !initInfo) return [];
    const { tokens, trace } = activeTrace;
    const vocab = initInfo.tokenizer.vocab;
    const qTokObj = tokens[resolvedQueryIdx];
    const qTok = formatTokenExplicit(qTokObj.text);
    const kTok = formatTokenExplicit(tokens[resolvedKeyIdx].text);
    const topId = trace.greedyNextTokenId;

    if (section.id === 1 || section.id === 2 || section.id === 3) {
      return [
        { label: 'Input length', value: `${state.prompt.length} chars → ${tokens.length} / 64 BPE tokens` },
        { label: 'Selected token', value: `"${qTok}" (ID #${qTokObj.id}, slot ${resolvedQueryIdx})` },
      ];
    }
    if (section.id === 4) {
      const focusId = pcaFocusVocabId ?? qTokObj.id;
      const nbs = wteWeights
        ? findCosineNeighbors(wteWeights, vocab, initInfo.manifest.config.d_model, focusId, 3)
        : [];
      const st = computeVectorStats(trace.tokEmb[resolvedQueryIdx]);
      return [
        { label: 'Vector norm', value: `||wte[#${qTokObj.id}]|| = ${formatNum(st.l2Norm, 3)}` },
        ...(nbs.length > 0
          ? [{ label: `Nearest to "${formatToken(vocab[focusId] ?? '')}"`, value: nbs.map((n) => `"${formatToken(n.text)}" ${n.cosine.toFixed(2)}`).join(', ') }]
          : []),
      ];
    }
    if (section.id === 5 || section.id === 6) {
      const lt = trace.layers[state.layer];
      const baseTop = baseline.trace.greedyNextTokenId;
      const rows = [
        { label: 'Residual highway', value: hasResidualAblation(state.ablation) ? 'CUT (skip off)' : 'Intact' },
        {
          label: 'Top prediction',
          value: `"${formatTokenExplicit(vocab[baseTop] ?? '')}"${ablated ? ` → "${formatTokenExplicit(vocab[topId] ?? '')}" (${(trace.finalProbs[topId] * 100).toFixed(1)}%)` : ` (${(trace.finalProbs[topId] * 100).toFixed(1)}%)`}`,
        },
      ];
      if (!lt.skipped && section.id === 6) {
        const s1 = computeVectorStats(lt.residualBeforeAttn[resolvedQueryIdx]);
        const s2 = computeVectorStats(lt.ln1Out[resolvedQueryIdx]);
        rows.push({ label: `Block ${state.layer} LN₁ std`, value: `${formatNum(s1.std, 3)} → ${formatNum(s2.std, 3)}` });
      }
      return rows;
    }
    if (section.id === 7) {
      const lt = trace.layers[state.layer];
      if (lt.skipped) return [{ label: `Block ${state.layer}`, value: 'Disabled by ablation' }];
      const active: ActiveLayerTrace = lt;
      if (activeSceneBeat === 'attn-2-dot-product') {
        const bd = computeDotProductBreakdown(
          active.attn.q[state.head][resolvedQueryIdx],
          active.attn.k[state.head][resolvedKeyIdx]
        );
        return [
          { label: 'Pair compared', value: `Q("${qTok}") · K("${kTok}")` },
          { label: 'Scaled score', value: `${formatNum(bd.rawDot, 3)} ÷ √32 = ${formatNum(bd.scaledScore, 3)}` },
        ];
      }
      const rowW = active.attn.attnWeights[state.head][resolvedQueryIdx];
      return [
        { label: 'Active slice', value: `Block ${state.layer} · Head ${state.head} · Query "${qTok}"` },
        { label: 'Row Softmax sum', value: `${rowW.reduce((a, b) => a + b, 0).toFixed(6)}` },
      ];
    }
    if (section.id === 8) {
      const lt = trace.layers[state.layer];
      if (lt.skipped) return [{ label: `Block ${state.layer}`, value: 'Disabled' }];
      return [
        { label: 'GELU probe', value: `GELU(${geluProbeX.toFixed(2)}) = ${geluTanh(geluProbeX).toFixed(4)}` },
        { label: 'Active neurons', value: `${countActiveNeurons(lt.mlp.hidden[resolvedQueryIdx], 0.05)} / 512 (>0.05) · ||Δ||=${formatNum(vectorL2Norm(lt.mlp.output[resolvedQueryIdx]), 2)}` },
      ];
    }
    if (section.id === 15 && wteWeights) {
      if (activeSceneBeat === 'ch7-4-training-replay' && replay) {
        const ck = replay.checkpoints[Math.min(replayIdx, replay.checkpoints.length - 1)];
        return [
          { label: `Checkpoint step ${ck.step}`, value: `val loss ${ck.val_loss.toFixed(3)}` },
          ...(ck.prompts[0] ? [{ label: 'Recorded output', value: `→ ${ck.prompts[0].completion}` }] : []),
        ];
      }
      const land = computeManualWeightLandscape(
        baseline.trace.lnFOut,
        baseline.trace.tokenIds,
        wteWeights,
        initInfo.tokenizer.vocab_size,
        weightDelta
      );
      if (land) {
        const { entries } = computePerTokenLoss(
          baseline.trace.lnFOut,
          baseline.trace.tokenIds,
          wteWeights,
          initInfo.tokenizer.vocab_size
        );
        return [
          { label: 'Live loss / PPL', value: `${land.currentLoss.toFixed(4)} (PPL ${Math.exp(land.currentLoss).toFixed(2)})` },
          { label: 'Gradient ∂L/∂w', value: `${land.gradient.toFixed(4)} (${entries.length} predicted tokens)` },
        ];
      }
    }
    if (section.id === 16) {
      const s = SCALE_STOPS[scaleIdx];
      const mult = Math.max(1, Math.round(s.params / initInfo.manifest.total_params));
      return [
        { label: s.label, value: `${s.params.toLocaleString()} params (${mult.toLocaleString()}×)` },
        { label: 'Shape', value: `${s.layers}L · d=${s.dModel.toLocaleString()} · ctx ${s.context.toLocaleString()}` },
      ];
    }
    const pool = computeSampledDistribution(trace.finalLogits, temperature, topK, topP);
    return [
      { label: 'Top logit', value: `"${formatTokenExplicit(vocab[topId] ?? '')}" z=${formatNum(trace.finalLogits[topId], 2)} (${(trace.finalProbs[topId] * 100).toFixed(1)}%)` },
      { label: 'Active pool', value: `${pool.length} tokens (τ=${temperature.toFixed(2)}, k=${topK}, p=${topP.toFixed(2)})` },
    ];
  }, [
    activeTrace,
    baseline,
    ablated,
    initInfo,
    section.id,
    activeSceneBeat,
    state.prompt,
    state.layer,
    state.head,
    state.ablation,
    resolvedQueryIdx,
    resolvedKeyIdx,
    pcaFocusVocabId,
    wteWeights,
    geluProbeX,
    temperature,
    topK,
    topP,
    weightDelta,
    replay,
    replayIdx,
    scaleIdx,
  ]);

  const handleSampleBurst = () => {
    if (!activeTrace || !initInfo) return;
    const dist = computeSampledDistribution(
      activeTrace.trace.finalLogits,
      temperature,
      activeSceneBeat === 'ch6-4-nucleus' ? topK : 512,
      activeSceneBeat === 'ch6-4-nucleus' ? topP : 1.0
    );
    const rolls: string[] = [];
    for (let i = 0; i < 10; i++) {
      rolls.push(formatToken(initInfo.tokenizer.vocab[sampleFromDistribution(dist)] ?? ''));
    }
    setSampleBurst(rolls);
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
    const nextPrompt = `${state.prompt}${piece}`;
    setDraftPrompt(nextPrompt);
    setState((prev) => ({ ...prev, prompt: nextPrompt, queryIdx: null, keyIdx: null }));
  };

  const copyLink = async () => {
    try {
      await navigator.clipboard.writeText(window.location.href);
      setCopied(true);
      setTimeout(() => setCopied(false), 1600);
    } catch {
      setCopied(false);
    }
  };

  const headOff = isHeadDisabled(state.ablation, state.layer, state.head);
  const resCut = hasResidualAblation(state.ablation);
  const lnFOff = isFinalLnDisabled(state.ablation);
  const attnOff = (state.ablation.disabledAttnBlocks ?? []).includes(state.layer);
  const mlpOff = (state.ablation.disabledMlpBlocks ?? []).includes(state.layer);
  const layerOff = (state.ablation.disabledLayers ?? []).includes(state.layer);
  const showTokenBar = !isOverlay2D && TOKEN_INTERACTIVE_BEATS.has(activeSceneBeat);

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
            setBpeStepIdx(0);
            setWeightDelta(0);
            setPcaFocusVocabId(null);
            setShowPresets(false);
            setState((prev) => ({
              ...prev,
              prompt: draftPrompt,
              queryIdx: null,
              keyIdx: null,
            }));
          }}
        >
          <input
            className="prompt-input"
            value={draftPrompt}
            onChange={(e) => setDraftPrompt(e.target.value)}
            placeholder="Type any sentence to run through the live 862k-parameter model..."
            aria-label="Prompt sentence"
          />
          <button
            type="button"
            className="mini-btn"
            onClick={() => setShowPresets((v) => !v)}
          >
            Examples
          </button>
          <button type="submit" className="primary-btn" disabled={busy || !initInfo}>
            {busy ? '…' : 'Run'}
          </button>

          {showPresets && (
            <div className="preset-menu" role="menu">
              {PRESET_PROMPTS.map((p) => (
                <button
                  key={p.id}
                  type="button"
                  className="preset-item"
                  onClick={() => {
                    setDraftPrompt(p.text);
                    setBpeStepIdx(0);
                    setWeightDelta(0);
                    setPcaFocusVocabId(null);
                    setShowPresets(false);
                    setState((prev) => ({
                      ...prev,
                      prompt: p.text,
                      queryIdx: null,
                      keyIdx: null,
                    }));
                  }}
                >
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
            onClick={() =>
              setState((prev) => ({ ...prev, lectureMode: !prev.lectureMode }))
            }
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

        <section className="stage-pane" aria-label="Interactive LLM Stage">
          <div className="stage-viewport">
            <div ref={mountRef} className="canvas-mount" />

            {activeView.kind === 'precision2d' && activeTrace && (
              <Precision2DStage
                beat={activeSceneBeat}
                layer={state.layer}
                queryIdx={resolvedQueryIdx}
                traceRes={activeTrace}
                bpeSteps={bpeSteps}
                bpeStepIdx={safeBpeStep}
                bpePlaying={bpePlaying}
                onSetBpeStep={(s) => {
                  setBpePlaying(false);
                  setBpeStepIdx(s);
                }}
                onToggleBpePlay={() => {
                  if (bpePlaying) {
                    setBpePlaying(false);
                  } else {
                    if (safeBpeStep >= bpeSteps.length - 1) setBpeStepIdx(0);
                    setBpePlaying(true);
                  }
                }}
                geluProbeX={geluProbeX}
                onChangeGeluX={setGeluProbeX}
                onSelectToken={(idx) =>
                  setState((prev) => ({ ...prev, queryIdx: idx, keyIdx: null }))
                }
              />
            )}

            {activeView.kind === 'runtime2d' &&
              activeView.runtimeLab &&
              activeTrace &&
              initInfo && (
                <RuntimeLabs2D
                  labId={activeView.runtimeLab}
                  prompt={state.prompt}
                  traceRes={activeTrace}
                  tokenizer={initInfo.tokenizer}
                  temperature={temperature}
                  onChangeTemperature={setTemperature}
                />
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
                  onClick={() =>
                    setState((prev) => ({ ...prev, lectureMode: false }))
                  }
                >
                  Show Book
                </button>
              </div>
            )}

            {hoverTip && !isOverlay2D && (
              <div
                className="stage-tooltip mono"
                style={{ left: hoverTip.x, top: hoverTip.y }}
              >
                <div className="stage-tooltip-title">{hoverTip.title}</div>
                <div>{hoverTip.detail}</div>
              </div>
            )}

            {!initInfo && !error && (
              <div className="loading-pill">
                Loading 862,464 real trained parameters…
              </div>
            )}
            {error && <div className="error-toast">{error}</div>}
          </div>

          <div className="stage-dock">
            <div className="dock-row">
              <div className="dock-group">
                {section.views.length > 1 && (
                  <div className="view-tabs" role="tablist" aria-label="Section visualizations">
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
                )}

                {activeSceneBeat === 'ch2-2-pca-cloud' && pcaFocusVocabId !== null && initInfo && (
                  <button type="button" className="mini-btn is-active" onClick={() => setPcaFocusVocabId(null)}>
                    Focus: “{formatToken(initInfo.tokenizer.vocab[pcaFocusVocabId] ?? '')}” ×
                  </button>
                )}

                {activeSceneBeat === 'ch2-5-rope' && (
                  <>
                    <label className="hud-slider mono">
                      <span>A:{ropeSlotA}</span>
                      <input type="range" min={0} max={24} value={ropeSlotA} onChange={(e) => setRopeSlotA(Number(e.target.value))} />
                    </label>
                    <label className="hud-slider mono">
                      <span>B:{ropeSlotB}</span>
                      <input type="range" min={0} max={24} value={ropeSlotB} onChange={(e) => setRopeSlotB(Number(e.target.value))} />
                    </label>
                  </>
                )}

                {activeSceneBeat === 'ch3-2-cut-highway' && (
                  <button
                    type="button"
                    className={`mini-btn ${resCut ? 'is-warm' : 'is-active'}`}
                    onClick={() => setState((prev) => ({ ...prev, ablation: toggleAllResiduals(prev.ablation) }))}
                  >
                    {resCut ? 'Reconnect Highway' : 'Cut Residual Highway'}
                  </button>
                )}

                {activeSceneBeat === 'ch3-4-rmsnorm' && (
                  <button
                    type="button"
                    className={`mini-btn ${lnFOff ? 'is-warm' : 'is-active'}`}
                    onClick={() => setState((prev) => ({ ...prev, ablation: toggleFinalLn(prev.ablation) }))}
                  >
                    {lnFOff ? 'Restore Final LN_f' : 'Disable Final LN_f'}
                  </button>
                )}

                {(activeSceneBeat === 'ch3-3-layernorm' ||
                  section.id === 7 ||
                  section.id === 8 ||
                  activeSceneBeat === 'ch8-1-ablation') && (
                  <>
                    <span className="dock-label">Block</span>
                    {[0, 1, 2, 3].map((l) => (
                      <button
                        key={l}
                        type="button"
                        className={`mini-btn mono ${state.layer === l ? 'is-active' : ''}`}
                        onClick={() => setState((prev) => ({ ...prev, layer: l }))}
                      >
                        {l}
                      </button>
                    ))}
                  </>
                )}

                {section.id === 7 && (
                  <>
                    <span className="dock-label">Head</span>
                    {[0, 1, 2, 3].map((h) => {
                      const off = isHeadDisabled(state.ablation, state.layer, h);
                      return (
                        <button
                          key={h}
                          type="button"
                          className={`mini-btn mono ${off ? 'is-warm' : state.head === h ? 'is-active' : ''}`}
                          onClick={() => setState((prev) => ({ ...prev, head: h }))}
                        >
                          H{h}
                        </button>
                      );
                    })}
                  </>
                )}

                {activeSceneBeat === 'attn-2-dot-product' && (
                  <>
                    <button
                      type="button"
                      className={`mini-btn ${dotPlaying ? 'is-active' : ''}`}
                      onClick={() => {
                        if (dotPlaying) setDotPlaying(false);
                        else {
                          setDotSweepDim(1);
                          setDotPlaying(true);
                        }
                      }}
                    >
                      {dotPlaying ? 'Pause' : 'Animate Q·K'}
                    </button>
                    <label className="hud-slider mono">
                      <span>{dotSweepDim}/32</span>
                      <input
                        type="range"
                        min={1}
                        max={32}
                        value={dotSweepDim}
                        onChange={(e) => {
                          setDotPlaying(false);
                          setDotSweepDim(Number(e.target.value));
                        }}
                      />
                    </label>
                  </>
                )}

                {activeSceneBeat === 'attn-4-mask-softmax' && (
                  <>
                    <button
                      type="button"
                      className={`mini-btn ${state.showPreSoftmax ? 'is-active' : ''}`}
                      onClick={() => setState((prev) => ({ ...prev, showPreSoftmax: !prev.showPreSoftmax }))}
                    >
                      {state.showPreSoftmax ? 'Raw Scores' : 'Softmax %'}
                    </button>
                    <button
                      type="button"
                      className={`mini-btn ${brokenZeroMask ? 'is-warm' : ''}`}
                      onClick={() => {
                        if (activeTrace && resolvedQueryIdx >= activeTrace.tokens.length - 1) {
                          setState((prev) => ({
                            ...prev,
                            queryIdx: Math.max(0, activeTrace.tokens.length - 4),
                          }));
                        }
                        setBrokenZeroMask((v) => !v);
                      }}
                    >
                      {brokenZeroMask ? 'Mask: 0 (Broken!)' : 'Test Mask = 0'}
                    </button>
                  </>
                )}

                {activeSceneBeat === 'attn-5-value-mixer' && (
                  <>
                    <button
                      type="button"
                      className={`mini-btn ${mixPlaying ? 'is-active' : ''}`}
                      onClick={() => {
                        if (mixPlaying) setMixPlaying(false);
                        else {
                          setMixProgress(0);
                          setMixPlaying(true);
                        }
                      }}
                    >
                      {mixPlaying ? 'Pause' : 'Animate Mix'}
                    </button>
                    <label className="hud-slider mono">
                      <span>{Math.round(mixProgress * 100)}%</span>
                      <input
                        type="range"
                        min={0}
                        max={1}
                        step={0.02}
                        value={mixProgress}
                        onChange={(e) => {
                          setMixPlaying(false);
                          setMixProgress(Number(e.target.value));
                        }}
                      />
                    </label>
                  </>
                )}

                {(activeSceneBeat === 'attn-5-value-mixer' || activeSceneBeat === 'attn-6-multihead-full') && (
                  <button
                    type="button"
                    className={`mini-btn ${headOff ? 'is-warm' : ''}`}
                    onClick={() =>
                      setState((prev) => ({
                        ...prev,
                        ablation: toggleHeadDisabled(prev.ablation, prev.layer, prev.head),
                      }))
                    }
                  >
                    {headOff ? `Re-enable H${state.head}` : `Disable H${state.head}`}
                  </button>
                )}

                {(activeSceneBeat === 'ch6-3-temperature' ||
                  activeSceneBeat === 'ch6-4-nucleus' ||
                  activeSceneBeat === 'ch6-5-autoregression') && (
                  <label className="hud-slider mono">
                    <span>τ:{temperature.toFixed(2)}</span>
                    <input type="range" min={0.1} max={2.0} step={0.05} value={temperature} onChange={(e) => setTemperature(Number(e.target.value))} />
                  </label>
                )}

                {(activeSceneBeat === 'ch6-4-nucleus' || activeSceneBeat === 'ch6-5-autoregression') && (
                  <>
                    <label className="hud-slider mono">
                      <span>k:{topK}</span>
                      <input type="range" min={1} max={40} step={1} value={topK} onChange={(e) => setTopK(Number(e.target.value))} />
                    </label>
                    <label className="hud-slider mono">
                      <span>p:{topP.toFixed(2)}</span>
                      <input type="range" min={0.1} max={1.0} step={0.05} value={topP} onChange={(e) => setTopP(Number(e.target.value))} />
                    </label>
                  </>
                )}

                {(activeSceneBeat === 'ch6-3-temperature' || activeSceneBeat === 'ch6-4-nucleus') && (
                  <button type="button" className="primary-btn" onClick={handleSampleBurst}>
                    Sample 10
                  </button>
                )}

                {activeSceneBeat === 'ch6-5-autoregression' && (
                  <button type="button" className="primary-btn" disabled={busy} onClick={handleStepAutoregressive}>
                    Step +1 Token
                  </button>
                )}

                {activeSceneBeat === 'ch7-3-manual-backprop' && activeView.kind === '3d' && (
                  <>
                    <label className="hud-slider mono">
                      <span>Δw:{weightDelta >= 0 ? '+' : ''}{weightDelta.toFixed(2)}</span>
                      <input type="range" min={-2.0} max={2.0} step={0.05} value={weightDelta} onChange={(e) => setWeightDelta(Number(e.target.value))} />
                    </label>
                    {weightDelta !== 0 && (
                      <button type="button" className="mini-btn" onClick={() => setWeightDelta(0)}>
                        Reset Δw
                      </button>
                    )}
                  </>
                )}

                {activeSceneBeat === 'ch7-4-training-replay' && replay && (
                  <label className="hud-slider mono">
                    <span>Step {replay.checkpoints[Math.min(replayIdx, replay.checkpoints.length - 1)].step}</span>
                    <input
                      type="range"
                      min={0}
                      max={Math.max(0, replay.checkpoints.length - 1)}
                      value={replayIdx}
                      onChange={(e) => setReplayIdx(Number(e.target.value))}
                    />
                  </label>
                )}

                {activeSceneBeat === 'ch7-5-hallucination' && (
                  <button
                    type="button"
                    className="primary-btn"
                    onClick={() => {
                      const text = 'The capital of France is a little girl named';
                      setDraftPrompt(text);
                      setState((prev) => ({ ...prev, prompt: text, queryIdx: null, keyIdx: null }));
                    }}
                  >
                    Load Hallucination Specimen
                  </button>
                )}

                {activeSceneBeat === 'ch8-1-ablation' && (
                  <>
                    <button type="button" className={`mini-btn ${headOff ? 'is-warm' : ''}`} onClick={() => setState((prev) => ({ ...prev, ablation: toggleHeadDisabled(prev.ablation, prev.layer, 3) }))}>
                      {headOff ? 'H3 Off' : 'Disable H3'}
                    </button>
                    <button type="button" className={`mini-btn ${attnOff ? 'is-warm' : ''}`} onClick={() => setState((prev) => ({ ...prev, ablation: toggleAttnBlock(prev.ablation, prev.layer) }))}>
                      {attnOff ? 'Attn Off' : 'Disable Attn'}
                    </button>
                    <button type="button" className={`mini-btn ${mlpOff ? 'is-warm' : ''}`} onClick={() => setState((prev) => ({ ...prev, ablation: toggleMlpBlock(prev.ablation, prev.layer) }))}>
                      {mlpOff ? 'MLP Off' : 'Disable MLP'}
                    </button>
                    <button type="button" className={`mini-btn ${layerOff ? 'is-warm' : ''}`} onClick={() => setState((prev) => ({ ...prev, ablation: toggleLayerDisabled(prev.ablation, prev.layer) }))}>
                      {layerOff ? 'Block Skipped' : 'Skip Block'}
                    </button>
                  </>
                )}

                {activeSceneBeat === 'ch8-2-scale' && (
                  <label className="hud-slider mono">
                    <span>{SCALE_STOPS[scaleIdx].label.split(' ')[0]}</span>
                    <input type="range" min={0} max={SCALE_STOPS.length - 1} value={scaleIdx} onChange={(e) => setScaleIdx(Number(e.target.value))} />
                  </label>
                )}
              </div>

              <div className="dock-group">
                {hasActiveAblation(state.ablation) && (
                  <button type="button" className="mini-btn is-warm" onClick={() => setState((prev) => ({ ...prev, ablation: {} }))}>
                    Reset Ablation
                  </button>
                )}
                {!isOverlay2D && (
                  <button type="button" className="mini-btn" onClick={() => stageRef.current?.resetCamera()}>
                    Reset View
                  </button>
                )}
              </div>
            </div>

            {sampleBurst.length > 0 &&
              (activeSceneBeat === 'ch6-3-temperature' || activeSceneBeat === 'ch6-4-nucleus') && (
                <div className="dock-tokens mono">
                  <span className="dock-label">10 draws:</span>
                  {sampleBurst.map((s, i) => (
                    <span key={i} className="burst-chip">{s}</span>
                  ))}
                </div>
              )}

            {showTokenBar && activeTrace && (
              <div className="dock-tokens" aria-label="Select token">
                <span className="dock-label">
                  {activeSceneBeat === 'attn-2-dot-product' ? 'Key:' : 'Token:'}
                </span>
                {activeTrace.tokens.map((tok, idx) => {
                  const isQ = idx === resolvedQueryIdx;
                  const isK = activeSceneBeat === 'attn-2-dot-product' && idx === resolvedKeyIdx;
                  const disabledKey = activeSceneBeat === 'attn-2-dot-product' && idx > resolvedQueryIdx;
                  return (
                    <button
                      key={`${tok.start}-${idx}`}
                      type="button"
                      disabled={disabledKey}
                      className={`tok-btn mono ${isQ ? 'is-query' : ''} ${isK ? 'is-key' : ''}`}
                      onClick={() => {
                        setPcaFocusVocabId(null);
                        setState((prev) =>
                          activeSceneBeat === 'attn-2-dot-product'
                            ? { ...prev, keyIdx: idx }
                            : { ...prev, queryIdx: idx, keyIdx: null }
                        );
                      }}
                    >
                      {formatToken(tok.text)}
                    </button>
                  );
                })}
              </div>
            )}
          </div>
        </section>
      </div>
    </div>
  );
}
