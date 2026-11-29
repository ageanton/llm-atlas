export type SceneBeatId =
  | 'ch1-1-extremes'
  | 'ch1-2-bpe-merges'
  | 'ch1-3-spaces-blindspot'
  | 'ch1-4-token-ids'
  | 'ch1-5-context-window'
  | 'ch2-1-wte-lookup'
  | 'ch2-2-pca-cloud'
  | 'ch2-3-order-blind'
  | 'ch2-4-wpe-add'
  | 'ch2-5-rope'
  | 'ch3-1-residual-bus'
  | 'ch3-2-cut-highway'
  | 'ch3-3-layernorm'
  | 'ch3-4-rmsnorm'
  | 'attn-1-problem'
  | 'attn-2-dot-product'
  | 'attn-3-scan-row'
  | 'attn-4-mask-softmax'
  | 'attn-5-value-mixer'
  | 'attn-6-multihead-full'
  | 'ch5-1-mlp-role'
  | 'ch5-2-expansion'
  | 'ch5-3-gelu'
  | 'ch5-4-wdown'
  | 'ch5-5-swiglu-moe'
  | 'ch6-1-logit-lens'
  | 'ch6-2-unembed'
  | 'ch6-3-temperature'
  | 'ch6-4-nucleus'
  | 'ch6-5-autoregression'
  | 'ch6-6-kv-quant'
  | 'ch7-1-step0'
  | 'ch7-2-cross-entropy'
  | 'ch7-3-manual-backprop'
  | 'ch7-4-training-replay'
  | 'ch7-5-hallucination'
  | 'ch8-1-ablation'
  | 'ch8-2-scale'
  | 'ch8-3-frontier-diff'
  | 'ch8-4-post-training'
  | 'ch8-5-capstone';

export interface PresetPrompt {
  id: string;
  label: string;
  text: string;
}

export const PRESET_PROMPTS: PresetPrompt[] = [
  {
    id: 'max-ball',
    label: 'Pronoun link (Max)',
    text: 'Once upon a time, a little dog named Max found a red ball. He',
  },
  {
    id: 'lily-cake',
    label: 'Story clause (Lily)',
    text: 'Lily wanted to bake a cake with her mom, so she',
  },
  {
    id: 'cat-mat',
    label: 'Short clause',
    text: 'The cat sat on the mat and looked at the',
  },
  {
    id: 'confident-error',
    label: 'Pattern vs. fact',
    text: 'The capital of France is a little girl named',
  },
];
