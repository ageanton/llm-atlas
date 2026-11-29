import { useMemo } from 'react';
import katex from 'katex';
import 'katex/dist/katex.min.css';
import type { SceneBeatId } from '../content/bookData';
import type { Edition } from '../state/bookState';

interface BeatFormulaSpec {
  tex: string;
  legend?: { color: string; label: string }[];
  workedExample?: {
    title: string;
    steps: string[];
  };
}

const BEAT_FORMULAS: Partial<Record<SceneBeatId, BeatFormulaSpec>> = {
  'ch2-2-pca-cloud': {
    tex: String.raw`\cos(\textcolor{#1d4ed8}{\mathbf{u}}, \textcolor{#b45309}{\mathbf{v}}) = \frac{\textcolor{#1d4ed8}{\mathbf{u}} \cdot \textcolor{#b45309}{\mathbf{v}}}{\|\textcolor{#1d4ed8}{\mathbf{u}}\|_2 \, \|\textcolor{#b45309}{\mathbf{v}}\|_2}`,
    legend: [
      { color: '#1d4ed8', label: 'Selected vector' },
      { color: '#b45309', label: 'Candidate neighbor' },
    ],
    workedExample: {
      title: '3-number worked example: Cosine similarity',
      steps: [
        'Suppose dog = [0.8, 0.6, 0.0] and cat = [0.6, 0.8, 0.0] (both length 1.0).',
        'Dot product = (0.8 × 0.6) + (0.6 × 0.8) + (0 × 0) = 0.96.',
        'Cosine = 0.96 / (1.0 × 1.0) = +0.96 — nearly identical direction.',
      ],
    },
  },
  'ch3-1-residual-bus': {
    tex: String.raw`H_{l+1} = \textcolor{#1d4ed8}{H_l} + \textcolor{#2563eb}{\Delta_{\text{Attn}}}(\text{Norm}_1(H_l)) + \textcolor{#b45309}{\Delta_{\text{MLP}}}(\text{Norm}_2(U_l))`,
  },
  'ch3-3-layernorm': {
    tex: String.raw`\text{LN}(\mathbf{v}) = \frac{\mathbf{v} - \mu}{\sqrt{\sigma^2 + \epsilon}} \odot \gamma + \beta, \qquad \text{RMSNorm}(\mathbf{v}) = \frac{\mathbf{v}}{\sqrt{\frac{1}{d}\|\mathbf{v}\|_2^2 + \epsilon}} \odot \gamma`,
  },
  'attn-2-dot-product': {
    tex: String.raw`A_h = \text{softmax}\!\left(\frac{\textcolor{#1d4ed8}{Q_h}\textcolor{#0f766e}{K_h}^\top}{\sqrt{d_k}} + \textcolor{#dc2626}{M}\right), \qquad Z_h = A_h \textcolor{#b45309}{V_h}`,
    legend: [
      { color: '#1d4ed8', label: 'Query Q' },
      { color: '#0f766e', label: 'Key K' },
      { color: '#dc2626', label: 'Causal Mask M' },
      { color: '#b45309', label: 'Value V' },
    ],
    workedExample: {
      title: '3-number worked example: Scaled dot product & Value blend',
      steps: [
        'Let q = [0.8, -0.5, 0.2] and k = [0.6, -0.4, -0.5] (d = 3).',
        'Pairwise products: +0.48 + 0.20 - 0.10 = +0.58; divided by √3 → score +0.335.',
        'If Softmax yields 70% on V("Max") = [1.0, 0.0, 0.4] and 30% on V("ball") = [0.0, 1.0, 0.2], the blended output is [0.70, 0.30, 0.34].',
      ],
    },
  },
  'ch5-3-gelu': {
    tex: String.raw`\text{MLP}(u) = \text{GELU}(u W_{\text{up}}^\top) W_{\text{down}}^\top = \sum_{m=1}^{512} \text{GELU}(k_m^\top u)\, v_m`,
    workedExample: {
      title: '3-number worked example: GELU gating',
      steps: [
        'x = -2.0 → GELU(-2.0) = -0.046 (unmatched pattern suppressed near zero).',
        'x =  0.0 → GELU(0.0)  =  0.000.',
        'x = +2.0 → GELU(+2.0) = +1.954 (strong match passes nearly untouched).',
      ],
    },
  },
  'ch6-3-temperature': {
    tex: String.raw`P_{\textcolor{#b45309}{\tau}}(v) = \frac{\exp(z_v / \textcolor{#b45309}{\tau})}{\sum_{u=1}^{|V|} \exp(z_u / \textcolor{#b45309}{\tau})}`,
    legend: [{ color: '#b45309', label: 'Temperature τ' }],
  },
  'ch7-3-manual-backprop': {
    tex: String.raw`\mathcal{L}(\theta) = -\frac{1}{T-1}\sum_{t=0}^{T-2} \log P_\theta(x_{t+1} \mid x_{\le t}), \qquad w_{\text{new}} = w - \eta\,\frac{\partial \mathcal{L}}{\partial w}`,
    workedExample: {
      title: '3-number worked example: Cross-entropy surprise',
      steps: [
        'True next word gets P = 0.90 → Loss = -ln(0.90) = 0.105 (tiny penalty).',
        'True next word gets P = 0.10 → Loss = -ln(0.10) = 2.303 (22× sharper).',
        'True next word gets P = 0.01 → Loss = -ln(0.01) = 4.605 (steep gradient push).',
      ],
    },
  },
};

interface MathFormulaProps {
  beatId?: SceneBeatId;
  edition: Edition;
}

export function MathFormula({ beatId, edition }: MathFormulaProps) {
  const spec = beatId ? BEAT_FORMULAS[beatId] : undefined;

  const html = useMemo(() => {
    if (!spec) return '';
    return katex.renderToString(spec.tex, {
      displayMode: true,
      throwOnError: false,
    });
  }, [spec]);

  if (!spec) return null;

  return (
    <div className="ed-disclosures">
      {edition !== 'beginner' && (
        <details className="ed-detail" open={edition === 'advanced'}>
          <summary className="ed-detail-summary">Equation</summary>
          <div className="ed-detail-body">
            <div
              className="katex-render"
              dangerouslySetInnerHTML={{ __html: html }}
            />
            {spec.legend && spec.legend.length > 0 && (
              <div className="math-legend">
                {spec.legend.map((item) => (
                  <span key={item.label} className="math-legend-item">
                    <span
                      className="math-dot"
                      style={{ backgroundColor: item.color }}
                    />
                    {item.label}
                  </span>
                ))}
              </div>
            )}
          </div>
        </details>
      )}

      {spec.workedExample && (
        <details className="ed-detail">
          <summary className="ed-detail-summary">
            {spec.workedExample.title}
          </summary>
          <div className="ed-detail-body">
            <ol className="worked-steps">
              {spec.workedExample.steps.map((step, i) => (
                <li key={i}>{step}</li>
              ))}
            </ol>
          </div>
        </details>
      )}
    </div>
  );
}
