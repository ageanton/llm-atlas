import type { Edition } from '../state/bookState';
import type { SceneBeatId } from './bookData';

export type RuntimeLabId =
  | 'chat-template'
  | 'input-tensors'
  | 'logit-processors'
  | 'detokenizer-buffer';

export interface SectionViewSpec {
  id: string;
  label: string;
  kind: '3d' | 'precision2d' | 'runtime2d';
  sceneBeat?: SceneBeatId;
  runtimeLab?: RuntimeLabId;
}

export interface PipelineSection {
  id: number;
  part: 'I' | 'II' | 'III' | 'IV';
  partTitle: string;
  pipelineLabel: string;
  title: string;
  shortTitle: string;
  formulaBeat?: SceneBeatId;
  views: SectionViewSpec[];
  prose: Record<Edition, string[]>;
}

export function editionDisplayName(ed: Edition): string {
  if (ed === 'beginner') return 'Beginner';
  if (ed === 'medium') return 'Medium';
  return 'Advanced';
}

export const PIPELINE_SECTIONS: PipelineSection[] = [
  {
    id: 1,
    part: 'I',
    partTitle: 'Entering the Machine',
    pipelineLabel: 'INPUT INTERFACE → CHAT TEMPLATE',
    title: 'Input Interface & Chat Templates',
    shortTitle: 'Chat Templates',
    views: [
      { id: 'tpl', label: 'Chat Template Lab', kind: 'runtime2d', runtimeLab: 'chat-template' },
    ],
    prose: {
      beginner: [
        'At its core, a Large Language Model does one surprisingly simple thing: it reads a sequence of text and predicts what small piece of text should come next. Part I is how your typed message gets prepared and translated into numbers the model can actually work with.',
        'Deep down, a language model does not know what a "chat" or a "question" is—it only knows how to continue whatever text you give it. If you hand a raw model a question, it might continue by writing more quiz questions instead of answering.',
        'To fix this, the **Input Interface** collects your message, any earlier turns in the conversation, and hidden system instructions, and hands them to a **Chat Template**. The Chat Template formats everything like a movie script, inserting invisible boundary markers such as `<|user|>` and `<|assistant|>`. By placing `<|assistant|>` right at the very end of the script, the app puts the model in a spot where the only natural continuation is a direct reply.',
      ],
      medium: [
        'Every piece of a Large Language Model exists to do one connected job: take a sequence of text, move it into a shared space of numbers where meaning and context can be reshaped, and predict which piece of text comes next. Part I is how raw human input gets translated into that workspace without losing structure or word order.',
        'A raw pretrained language model has no idea what a "chatbot," a "user," or an "answer" is. All it knows how to do is continue whatever document you hand it. If you feed a raw model `"What is the capital of France?"`, it might happily continue with `"2. What is the capital of Spain? 3. What is the capital of Italy?"` because that looks like a worksheet it read during training.',
        'The **Input Interface** gathers your message, any hidden system instructions, earlier chat turns, and tool definitions, and hands them to the **Chat Template**. The Chat Template wraps everything into one flat script using special boundary markers—like `<|system|>`, `<|user|>`, `<|assistant|>`, and `<|eot|>` (end of turn). Because these markers are reserved IDs that never show up in normal typing, the model learns to treat them like stage directions. By ending the script with `<|assistant|>`, the app parks the model right on the edge of a turn where the most natural continuation is a direct answer.',
      ],
      advanced: [
        'Every component in a Large Language Model exists to serve one unifying mathematical goal: given a sequence of symbols $x_{<t}$, compute the exact probability distribution $P_\\theta(x_t \\mid x_{<t})$ over the next symbol in a shared high-dimensional vector space, $\\mathbb{R}^{d_{\\text{model}}}$. Part I is the translation bridge that takes raw human intent and places it into that geometric workspace.',
        'A pretrained neural network has no native concept of a "user," an "assistant," or a "conversation." Left alone, it is purely a document continuation engine: if you feed it a question, it is just as likely to generate a second quiz question as an answer.',
        'The **Input Interface** collects the user\'s raw text, any system instructions, conversation history, and tool definitions, and hands them to the **Chat Template**. The Chat Template serializes that structured dialogue into a single flat string punctuated by reserved control tokens—such as `<|system|>`, `<|user|>`, `<|assistant|>`, and `<|eot|>` (end of turn). Because these control tokens are assigned dedicated vocabulary IDs that never appear in normal user text, they act as structural delimiters inside the model\'s context. By ending the formatted string with `<|assistant|>`, the runtime places the model on the exact syntactic cliff where the highest-probability continuation is a helpful assistant reply.',
      ],
    },
  },
  {
    id: 2,
    part: 'I',
    partTitle: 'Entering the Machine',
    pipelineLabel: 'TOKENIZER (BPE)',
    title: 'Tokenization & Byte-Pair Encoding',
    shortTitle: 'Tokenizer',
    views: [
      { id: 'bpe2d', label: 'BPE Welder', kind: 'precision2d', sceneBeat: 'ch1-2-bpe-merges' },
      { id: 'ext', label: 'Chars vs. Subwords', kind: '3d', sceneBeat: 'ch1-1-extremes' },
      { id: 'space', label: 'Spaces & Blindspot', kind: '3d', sceneBeat: 'ch1-3-spaces-blindspot' },
    ],
    prose: {
      beginner: [
        'Computers cannot do math on English words directly—they need numbers. Once the Chat Template creates one clean script, the **Tokenizer** slices it into numbered chunks from a fixed dictionary (our miniature model has 512 pieces; giant models have 100,000 or more).',
        'Why not split text into individual letters, or into whole words? Splitting into single letters makes sentences much longer and harder to process, while using whole words immediately breaks on typos, new names, or code. Instead, LLMs use common word pieces (**subword tokens**): frequent words like `"dog"` stay whole, while unusual words split into familiar pieces. Notice that spaces stay glued to the front of words (so `" dog"` and `"dog"` are separate entries), and once a multi-letter chunk becomes a single solid ID, the model no longer sees its individual letters directly—which is why LLMs can make silly mistakes counting letters in a word like `"strawberry"`.',
      ],
      medium: [
        'Neural networks cannot do arithmetic on English letters; they only understand numbers. Once the Chat Template builds a single string, the **Tokenizer** chops it into numbered chunks from a fixed dictionary (512 entries in our miniature model; 32,000 to 256,000+ in frontier models).',
        'Why not just split by individual letters or whole words? Both naive approaches break. Splitting into single letters makes sentences roughly four times longer, which slows down Attention dramatically. Splitting into whole words breaks the moment someone types a typo, a new name (`"Maxzilla"`), or a piece of code.',
        'Modern LLMs solve this with **Byte-Pair Encoding (BPE)**. Before the model is ever trained, BPE scans a huge text corpus starting from single characters and repeatedly glues together the most frequent neighboring pairs (`"t"` + `"h"` becomes `"th"`, then `"th"` + `"e"` becomes `"the"`) until the dictionary is full. Common words stay whole; rare words gracefully split into familiar subword pieces. Notice two crucial side effects: BPE glues leading spaces onto words (so `" dog"` and `"dog"` are different IDs, making text cleanly reversible), and once a multi-letter chunk becomes a single solid ID, the neural network never sees its individual letters directly—which is why LLMs famously stumble when counting the R\'s in `"strawberry"`.',
      ],
      advanced: [
        'Neural networks cannot differentiate with respect to characters; they operate strictly on numeric tensors. Once the Chat Template produces a flat string, the **Tokenizer** slices it into a sequence of discrete integer IDs from a fixed vocabulary $V$ (512 tokens in our miniature specimen; 32,000 to 256,000+ in frontier models).',
        'Modern LLMs use subword tokenization—most commonly **Byte-Pair Encoding (BPE)** or Unigram LM. Character-level encoding inflates sequence length $T$ by roughly $4\\times$ (which quadratically inflates attention cost), while word-level encoding fails on typos, code, and novel names. BPE resolves this tension by starting from base bytes/characters and iteratively merging the most frequent adjacent pairs in a training corpus into a rank-ordered merge table. During encoding, regex pre-tokenization binds leading spaces directly to words (so `" dog"` and `"dog"` are distinct IDs, making detokenization lossless), and greedy merges compress frequent words into single IDs while splitting rare strings into smaller stems. Because multi-character chunks enter the model as atomic integer IDs, the Transformer never directly observes individual letters inside a merged token—the exact mechanical reason LLMs struggle with character-counting tasks like `"strawberry"` unless they have memorized the spelling inside their weights.',
      ],
    },
  },
  {
    id: 3,
    part: 'I',
    partTitle: 'Entering the Machine',
    pipelineLabel: 'TOKEN IDS + ATTENTION MASK + POSITION IDS',
    title: 'Input Tensors: Token IDs, Attention Mask, & Position IDs',
    shortTitle: 'Input Tensors',
    views: [
      { id: 'tensors', label: 'Live Tensors Table', kind: 'runtime2d', runtimeLab: 'input-tensors' },
      { id: 'ctx', label: '64-Slot Context Desk', kind: '3d', sceneBeat: 'ch1-5-context-window' },
      { id: 'ids', label: 'Raw Integer IDs', kind: '3d', sceneBeat: 'ch1-4-token-ids' },
    ],
    prose: {
      beginner: [
        'The Tokenizer doesn\'t just pass along one list of numbers—it hands the model three neatly matched lists so there is zero confusion about what it is reading:',
        '- **Token IDs:** The dictionary numbers for each piece of your text (for example, `#42, #189, #12`).',
        '- **Position IDs:** The slot numbers (`0, 1, 2, ...`) telling the model where each piece sits in the sentence, up to the model\'s maximum desk size (its **Context Window**).',
        '- **Attention Mask:** When servers handle several users at once, shorter prompts are padded with blank filler slots so everything lines up cleanly. The Attention Mask simply marks which slots are real words and which are blank filler to ignore.',
      ],
      medium: [
        'The Tokenizer does not just hand the model a bare list of IDs. It packs three aligned arrays—each of length `T` (capped at the model\'s context window, `64` slots in our miniature model or up to `1,000,000+` in frontier models):',
        '- **Token IDs:** The dictionary numbers representing each chunk of your text (for example, `[42, 189, 12, ...]`).',
        '- **Position IDs:** The exact slot numbers `[0, 1, 2, ..., T-1]` marking where each token sits. Tracking positions explicitly matters later during fast generation, when a single newly generated word arrives at slot `412` rather than slot `0`.',
        '- **Attention Mask:** Real AI servers process many users\' prompts at once in a single rectangular GPU batch. Because some prompts are shorter than others, shorter rows get padded with dummy filler tokens. The Attention Mask marks real tokens as `1` and dummy padding as `0` so the model completely ignores the filler.',
      ],
      advanced: [
        'The Tokenizer does not hand the model a bare list of integers; it constructs three synchronized **Input Tensors** of length $T$ (capped at the model\'s context window $T_{\\max}$):',
        '- **Token IDs** $x \\in \\{0, \\dots, |V|-1\\}^T$: The categorical dictionary indices representing the text.',
        '- **Position IDs** $p = [0, 1, \\dots, T-1]$: Explicit slot indices tracking each token\'s sequential location. These become essential during batched inference or KV-cached decoding, where a single new token may arrive at position $p = [412]$ rather than $0$.',
        '- **Attention Mask** $M_{\\text{pad}} \\in \\{0, 1\\}^T$: When a server batches multiple prompts of different lengths together in one GPU pass, shorter prompts are padded with dummy tokens so all rows form a clean rectangle. The attention mask flags real tokens (`1`) versus padding (`0`) so padding tokens receive $-\\infty$ attention weight and never contaminate real representations.',
      ],
    },
  },
  {
    id: 4,
    part: 'I',
    partTitle: 'Entering the Machine',
    pipelineLabel: 'TOKEN EMBEDDING + POSITIONAL INFO',
    title: 'Token Embeddings & Positional Geometry',
    shortTitle: 'Embeddings & RoPE',
    formulaBeat: 'ch2-2-pca-cloud',
    views: [
      { id: 'pca', label: '3D PCA Cloud', kind: '3d', sceneBeat: 'ch2-2-pca-cloud' },
      { id: 'wte', label: 'wte Lookup', kind: '3d', sceneBeat: 'ch2-1-wte-lookup' },
      { id: 'wpe', label: 'wte + wpe → h₀', kind: '3d', sceneBeat: 'ch2-4-wpe-add' },
      { id: 'rope', label: 'RoPE Wheel', kind: '3d', sceneBeat: 'ch2-5-rope' },
    ],
    prose: {
      beginner: [
        'A Token ID like `#104` is just an arbitrary locker number—word `#104` has nothing in common with word `#105`. To give words real meaning the math can work with, the model looks up each ID in a giant learned coordinate book called the **Token Embedding table**. This swaps each ID for a list of numbers (128 numbers in our miniature model; thousands in frontier models) that describes how that word behaves in language. Through training, words with similar roles naturally end up pointing in similar directions.',
        'Still, one crucial ingredient is missing: **word order**. `"The dog chased the ball"` and `"The ball chased the dog"` use the exact same words. To tell them apart, the model adds **Positional Information**—either by adding a learned slot tag to each word\'s numbers (as in our miniature model) or by gently rotating each word\'s internal vectors by an angle based on its slot (called **RoPE**, used in modern giant models so they can track exact distances across huge documents).',
        'Now every word in your prompt is a rich list of numbers carrying both its basic meaning and its place in line—ready to enter the core engine.',
      ],
      medium: [
        'Here is the first big hurdle: a Token ID like `#104` is just an arbitrary locker number. Token `#104` is not mathematically "close" to `#105`. If you fed raw ID numbers into the network, it would mistakenly assume `#200` is "twice as big" as `#100`.',
        'To turn locker numbers into real meaning, each ID looks up its own row in a learned coordinate table called the **Token Embedding Matrix (`wte`)**, trading one integer for a list of `128` learned numbers (or `4,096` to `16,384` in frontier models). During training, words that play similar roles in sentences naturally drift so their lists of numbers point in similar directions—forming a geometric map of meaning where `"dog"`, `"cat"`, and `"Max"` live in related neighborhoods.',
        'Still, one piece is missing: **word order**. Without order, `"The dog chased the ball"` and `"The ball chased the dog"` hand the model the exact same five vectors, and Attention cannot tell who chased whom. LLMs fix this in one of two ways:',
        '- **Learned Positional Embeddings (`wpe`):** Used in GPT-2 and our miniature model, a second table stores one `128`-number tag for each slot (`0` through `63`) and simply adds it onto the token\'s vector (`meaning + slot`). High-dimensional space is so roomy that meaning and position ride together without scrambling each other—though this hard-caps the model at `64` tokens.',
        '- **Rotary Position Embeddings (RoPE):** Used in modern frontier models like Llama and Gemini, RoPE skips adding a slot tag at the start. Instead, inside every attention layer, it pairs up numbers in each word\'s Query and Key vectors and spins them like clock hands by an angle based on the word\'s slot. The brilliant payoff: when two words are compared, the angle between their clock hands depends *only* on how far apart they are (`slot B minus slot A`)—so the model generalizes effortlessly across massive documents.',
        'That combined grid of `[T, 128]` numbers is the starting state that enters the Transformer stack.',
      ],
      advanced: [
        'Integer IDs carry no metric meaning—token `#104` is not mathematically closer to `#105` than to `#412`. To enter continuous geometry, each token ID indexes a row of the learned **Token Embedding Matrix** $W_E \\in \\mathbb{R}^{|V| \\times d_{\\text{model}}}$, lifting each symbol into a dense vector of $d_{\\text{model}}$ real numbers ($128$ in our specimen; $4{,}096$ to $16{,}384+$ in frontier models). Because $W_E$ is trained end-to-end by next-token prediction, tokens that play similar predictive roles self-organize into similar angular directions in $\\mathbb{R}^{d_{\\text{model}}}$.',
        'However, self-attention is strictly permutation-equivariant: without positional information, `"The dog chased the ball"` and `"The ball chased the dog"` produce the exact same multiset of vectors. Models inject order in one of two ways:',
        '- **Learned Absolute Positional Embeddings ($W_P$):** Used in GPT-2 and our miniature specimen, a learned table $W_P \\in \\mathbb{R}^{T_{\\max} \\times d_{\\text{model}}}$ adds a slot-specific vector element-wise to each token embedding:',
        '$$H_0[t] = W_E[x_t] + W_P[p_t] \\in \\mathbb{R}^{d_{\\text{model}}}$$',
        'High-dimensional geometry allows semantic and positional subspaces to coexist additively without destructive interference, though $W_P$ rigidly hard-caps sequence length at $T_{\\max}$.',
        '- **Rotary Position Embeddings (RoPE):** Used in modern frontier LLMs (Llama, Gemini, DeepSeek), RoPE omits additive $W_P$ entirely. Instead, inside every attention layer, it pairs consecutive dimensions of Query and Key vectors and rotates each 2D pair by an angle $m \\theta_i$ proportional to position $m$. By orthogonality of rotation matrices, $(R_m q)^\\top (R_n k) = q^\\top R_{n-m} k$—meaning attention dot products depend purely on **relative distance** $(n - m)$ while preserving vector norms and extrapolating cleanly to massive context windows.',
        'The output $H_0 \\in \\mathbb{R}^{T \\times d_{\\text{model}}}$ is the starting state that enters the Transformer stack.',
      ],
    },
  },
  {
    id: 5,
    part: 'II',
    partTitle: 'The Transformer Stack',
    pipelineLabel: 'RESIDUAL STREAM HIGHWAY',
    title: 'The Residual Stream',
    shortTitle: 'Residual Stream',
    formulaBeat: 'ch3-1-residual-bus',
    views: [
      { id: 'bus', label: 'Residual Highway', kind: '3d', sceneBeat: 'ch3-1-residual-bus' },
      { id: 'cut', label: 'Break-It: Cut Skip', kind: '3d', sceneBeat: 'ch3-2-cut-highway' },
    ],
    prose: {
      beginner: [
        'The heart of an LLM is a stack of identical layers (4 layers in our miniature model; 32 to 128+ in frontier models). Every layer works on the exact same set of word vectors, refining them one round at a time.',
        'The single most important rule of a Transformer is that **layers never erase what came before**. Picture an unbroken conveyor belt—called the **Residual Stream**—carrying every word\'s numbers straight from the start of the stack to the finish line.',
        'Each layer simply reads a copy of what is on the belt, figures out a small adjustment note, and **adds** that note onto the existing numbers. Because nothing is overwritten, early facts (like the original word or who a sentence is about) stay safely readable dozens of layers later. This unbroken path is also what lets learning signals travel cleanly all the way back to Layer 0 during training.',
      ],
      medium: [
        'Everything inside the brain of the LLM happens to that exact same `[T, 128]` grid as it passes through `N` stacked Transformer blocks (`4` in our miniature model; `32` to `128+` in frontier models). Every block runs a tightly coupled two-stroke cycle: **move clues across words (Attention)**, then **react to those combined clues privately (MLP)**.',
        'A Transformer block **never overwrites** its input. Instead, imagine an unbroken central highway—the **Residual Stream**—running straight from the embedding layer to the finish line. Every Attention block and MLP block simply reads a copy of what is on the highway, computes a targeted adjustment note, and **adds (`+`)** that note back onto the highway.',
        'This single design choice is what holds deep LLMs together for two reasons. First, because nothing is erased, early facts (like the exact original word or a character\'s name) stay safely readable dozens of layers later in the exact same `128`-number coordinate language. Second, during training, error signals can travel straight backward along those addition junctions all the way to Block 0 without fading out. If you cut these skip connections in a live model, its predictions collapse immediately.',
      ],
      advanced: [
        'Everything inside the core neural network happens to the exact same $[T, d_{\\text{model}}]$ tensor passing through $N$ identical Transformer blocks ($N=4$ in our specimen; $32$ to $128+$ in frontier models). Each block has its own distinct learned weights and executes the same coupled two-stroke cycle: **mixing information across tokens (Attention)**, followed by **computing non-linear consequences per token (MLP)**.',
        'A Transformer block never overwrites its input. Instead, $H_l$ flows down an unbroken central highway—the **Residual Stream**—and every Attention and MLP sub-layer reads a copy of it, computes a targeted update ($\\Delta$), and adds that update back onto the highway:',
        '$$U_l = H_l + \\text{Attn}_l\\big(\\text{Norm}_1(H_l)\\big)$$',
        '$$H_{l+1} = U_l + \\text{MLP}_l\\big(\\text{Norm}_2(U_l)\\big)$$',
        'Unrolling all $N$ blocks reveals the unifying geometry of the entire architecture:',
        '$$H_N = H_0 + \\sum_{l=0}^{N-1} \\left(\\Delta_{\\text{attn}}^{(l)} + \\Delta_{\\text{mlp}}^{(l)}\\right)$$',
        'Every layer reads from and writes to the **same shared coordinate basis** $\\mathbb{R}^{d_{\\text{model}}}$. Features written by Layer 0 (such as lexical identity or syntax) remain directly readable by Layer 3 or Layer 80 unless explicitly canceled. Crucially for training, the derivative of $x + F(x)$ with respect to $x$ contains the identity matrix $I$, creating an unobstructed gradient superhighway from the final loss all the way back to $W_E$.',
      ],
    },
  },
  {
    id: 6,
    part: 'II',
    partTitle: 'The Transformer Stack',
    pipelineLabel: 'PRE-NORM (LAYERNORM / RMSNORM)',
    title: 'Pre-Normalization: LayerNorm & RMSNorm',
    shortTitle: 'Normalization',
    formulaBeat: 'ch3-3-layernorm',
    views: [
      { id: 'ln1', label: 'Pre-LayerNorm LN₁', kind: '3d', sceneBeat: 'ch3-3-layernorm' },
      { id: 'rms', label: 'RMSNorm & Final LN_f', kind: '3d', sceneBeat: 'ch3-4-rmsnorm' },
    ],
    prose: {
      beginner: [
        'Because layers keep adding new numbers onto the conveyor belt round after round, some word vectors naturally grow way too loud while others shrink too quiet. Feeding unbalanced numbers into later layers makes the math erratic.',
        'Right before each major step inside a layer, the model passes a copy of each word\'s numbers through **Pre-Normalization**—an automatic volume leveler (**LayerNorm** in classic models, or a faster, streamlined version called **RMSNorm** in modern models). It keeps every word\'s numbers in a steady, healthy range without ever mixing different words together or disturbing the main conveyor belt.',
      ],
      medium: [
        'Because every block keeps adding new numbers onto the highway, some token vectors inevitably grow too loud while others shrink too quiet. Feeding wildly scaled numbers into matrix multiplications causes calculations to blow up.',
        'To keep the math steady without disturbing the main highway, Transformers place an automatic volume leveler—**Pre-Normalization**—right before Attention and right before the MLP:',
        '- **LayerNorm** (used in our miniature model) looks at one token\'s `128` numbers, shifts their average to `0`, scales their spread to `1`, and then applies learned volume (`gamma`) and offset (`beta`) knobs so the layer can still emphasize important channels.',
        '- **RMSNorm** (used in most modern frontier LLMs) skips subtracting the average and drops the offset knob, dividing strictly by the vector\'s overall size (its root-mean-square). Engineers discovered this gives the exact same stability while running noticeably faster on GPUs.',
        'Normalization never mixes different words together—it cleans up each token\'s numbers in isolation.',
      ],
      advanced: [
        'Because additive updates accumulate along the residual spine across dozens of layers, vector magnitudes naturally drift and grow. Passing unnormalized vectors into matrix multiplications and Softmax causes numerical instability and exploding gradients.',
        'To prevent this without disturbing the clean residual spine, modern Transformers use **Pre-Normalization**, placing a normalization gate immediately *before* each sub-layer:',
        '- **LayerNorm** (used in our specimen) standardizes each token\'s $d_{\\text{model}}$ channels independently to zero mean and unit variance, then applies learned per-channel scale ($\\gamma$) and bias ($\\beta$):',
        '$$\\text{LN}(v) = \\frac{v - \\mu}{\\sqrt{\\sigma^2 + \\epsilon}} \\odot \\gamma + \\beta$$',
        '- **RMSNorm** (used in most frontier LLMs) drops mean-centering and bias $\\beta$, dividing strictly by the root-mean-square magnitude:',
        '$$\\text{RMSNorm}(v) = \\frac{v}{\\sqrt{\\frac{1}{d}\\sum_{i=1}^d v_i^2 + \\epsilon}} \\odot \\gamma$$',
        'This eliminates a full reduction pass per token on GPUs while retaining the scale invariance needed for stable deep training. No information crosses between tokens during normalization.',
      ],
    },
  },
  {
    id: 7,
    part: 'II',
    partTitle: 'The Transformer Stack',
    pipelineLabel: 'MULTI-HEAD SELF-ATTENTION (Q/K/V, MASK, SOFTMAX, W_o)',
    title: 'Multi-Head Self-Attention',
    shortTitle: 'Self-Attention',
    formulaBeat: 'attn-2-dot-product',
    views: [
      { id: 'a1', label: '1. Problem', kind: '3d', sceneBeat: 'attn-1-problem' },
      { id: 'a2', label: '2. One Q·K', kind: '3d', sceneBeat: 'attn-2-dot-product' },
      { id: 'a3', label: '3. Scan Row', kind: '3d', sceneBeat: 'attn-3-scan-row' },
      { id: 'a4', label: '4. Mask & Softmax', kind: '3d', sceneBeat: 'attn-4-mask-softmax' },
      { id: 'a5', label: '5. Value Mix A·V', kind: '3d', sceneBeat: 'attn-5-value-mixer' },
      { id: 'a6', label: '6. Matrix & 4 Heads', kind: '3d', sceneBeat: 'attn-6-multihead-full' },
    ],
    prose: {
      beginner: [
        'Consider the word **`bank`** in *"She sat by the river **bank**"* versus *"She walked into the **bank**."* At the start of the model, the dictionary hands **`bank`** the exact same starting numbers in both sentences. **Self-Attention** is the *only* place in the entire LLM where words can look at other words to clear up that confusion.',
        'Inside Attention, every word creates three quick roles from its numbers:',
        '- A **Query** (*"What clue am I looking for?"* — e.g., `"bank"` asking if anyone mentioned water or money).',
        '- A **Key** (*"What label do I advertise?"* — e.g., `"river"` advertising water and nature).',
        '- A **Value** (*"If you pick me, here is the adjustment note to add to your meaning."*).',
        'Each word compares its Query against every earlier word\'s Key to get a match score. A **Causal Mask** blocks every word from peeking ahead at future words (which haven\'t happened yet), and **Softmax** turns the surviving match scores into a clean 100% attention budget. Then the word blends the matching earlier words\' **Values** according to those percentages and adds the result onto its own numbers on the conveyor belt. Just like that, generic `"bank"` shifts into `"river-bank"`.',
        'Instead of doing this just once, each layer runs several **Attention Heads** side-by-side—so one head can track grammar, another can track punctuation, and another can link `"He"` back to `"Max"` all at the same time. *(Modern frontier models often share Keys and Values across groups of heads—called **GQA**—to save memory on long conversations.)*',
      ],
      medium: [
        'Consider the word **`bank`** in *"She sat by the river **bank**"* versus *"She walked into the **bank**."* At the start of the model, `wte` hands **`bank`** the exact same `128` numbers in both sentences. Self-Attention is the **only** place in the entire Transformer where **`bank`** can look back at **`river`** and figure out what kind of bank it is.',
        'Why not just average **`bank`** with all earlier words? Because in a long paragraph, averaging turns everything into gray soup where useless words like `"the"` drown out `"river"`. Why not just compare `bank` and `river` with a direct dot product? Because a direct dot product only matches words that are *already similar*—in `"a little dog named Max found a red ball. He"`, the word `"He"` is not similar to `"Max"`, yet it needs to find him.',
        'Attention solves this by multiplying each token by **three separate learned weight grids** (`W_q`, `W_k`, `W_v`) and splitting the `128` numbers into `4` parallel **Heads** (each `32` numbers wide) so a word can track `4` different clues at once:',
        '1. **Query (`Q`) meets Key (`K`):** Each word creates a **Query** (*"what clue am I searching for?"*) and a **Key** (*"what label do I advertise?"*). Comparing `"He"`\'s Query against `"Max"`\'s Key multiplies their `32` numbers pair-by-pair and sums them into one match score, divided by `sqrt(32)` so the scores don\'t grow too extreme and jam up Softmax.',
        '2. **Causal Mask (No Peeking Ahead):** Because the model processes all tokens in parallel during training, token `5` could cheat by reading token `6`. Before Softmax, every future slot is overwritten with negative infinity (`-∞`). Why `-∞` instead of `0`? Because Softmax uses exponents, and `exp(0) = 1`, which would still give future words real weight! Only `exp(-∞) = 0` seals off the future completely.',
        '3. **Row-Wise Softmax:** Softmax converts each word\'s surviving scores into percentages between `0%` and `100%` that sum to `1.0`. Now earlier words compete for a fixed `100%` spotlight.',
        '4. **Copying Meaning (`Value` + `W_o`):** Here is the key insight: Attention does not just highlight `"river"` or `"Max"`. Each earlier word also prepared a **Value (`V`)**—not a copy of the word itself, but a directional nudge (like `+water, -finance`). Multiplying the percentages by those Values blends them together, concatenates all `4` heads back to `128` numbers, passes through `W_o`, and adds the nudge onto `"bank"`\'s vector on the highway.',
        '*(In frontier LLMs, storing separate Keys and Values for 64+ heads eats huge GPU memory during long chats, so models use **Grouped-Query Attention (GQA)**—letting groups of Query heads share one Key and Value head—or **Multi-Head Latent Attention (MLA)** to compress K and V dramatically.)*',
      ],
      advanced: [
        'Self-Attention is the **only** operation in the entire Transformer where different token positions communicate. A direct dot product between raw embeddings fails because a pronoun like `"He"` is not semantically similar to `"Max"`—it needs to *search* for a noun, while `"Max"` needs to *advertise* itself as one.',
        'Attention solves this by projecting the normalized stream $X = \\text{Norm}_1(H_l) \\in \\mathbb{R}^{T \\times d_{\\text{model}}}$ through three separate learned weight matrices—$W_Q$, $W_K$, and $W_V$—and slicing each result along the channel axis into $H$ parallel **Attention Heads** of dimension $d_k = d_{\\text{model}} / H$ ($4$ heads of $d_k = 32$ in our specimen):',
        '1. **Scaled Dot-Product Compatibility:** Each head computes all pairwise Query-Key inner products, divided by $\\sqrt{d_k}$:',
        '$$S_h = \\frac{Q_h K_h^\\top}{\\sqrt{d_k}} \\in \\mathbb{R}^{T \\times T}$$',
        'Under unit-variance inputs, summing $d_k$ products yields variance $d_k$; dividing by $\\sqrt{d_k}$ restores unit variance so downstream Softmax does not saturate into flat zero-gradient cliffs.',
        '2. **Causal Masking:** To prevent token $i$ from peeking at future tokens $j \\gt i$ during parallel training, an upper-triangular mask overwrites every future score with $-\\infty$ (combined with any padding mask $M_{\\text{pad}}$). Setting future entries to $0$ would fail because $e^0 = 1$; only $e^{-\\infty} = 0$ strictly seals the arrow of time.',
        '3. **Row-Wise Softmax:** Exponentiating and normalizing each row produces lower-triangular attention weights $A_h \\in [0, 1]^{T \\times T}$ summing to $1.0$ per row, turning raw scores into a competitive probability budget over past tokens.',
        '4. **Value Transport & Output Projection ($W_O$):** Attention does not merely highlight words—it copies features. Each head computes the convex combination $Z_h = A_h V_h \\in \\mathbb{R}^{T \\times d_k}$, concatenates all $H$ heads back to $[T, d_{\\text{model}}]$, and projects through $W_O$ onto the residual stream.',
        'Functionally, every head factorizes into two coupled linear circuits: the **QK circuit** ($W_{Q,h}^\\top W_{K,h}$) decides *where* to read, while the **OV circuit** ($W_{O,h} W_{V,h}$) decides *what* feature subspace to copy from source token $j$ into destination token $i$. Because all $H$ heads sum additively via $W_O$, a single layer can simultaneously resolve local syntax, punctuation, and long-range pronoun references in parallel. *(To shrink KV-cache memory during long-context inference, frontier LLMs replace standard MHA with **Grouped-Query Attention (GQA)**, where groups of Query heads share a single Key and Value head, or **Multi-Head Latent Attention (MLA)**, which compresses K and V into a shared low-rank latent vector.)*',
      ],
    },
  },
  {
    id: 8,
    part: 'II',
    partTitle: 'The Transformer Stack',
    pipelineLabel: 'MLP / FFN (UP, ACTIVATION, DOWN, MoE)',
    title: 'Feed-Forward Network (MLP) & Mixture of Experts',
    shortTitle: 'MLP / FFN',
    formulaBeat: 'ch5-3-gelu',
    views: [
      { id: 'gelu2d', label: 'GELU & 512 Neurons', kind: 'precision2d', sceneBeat: 'ch5-3-gelu' },
      { id: 'exp', label: '4× Expansion', kind: '3d', sceneBeat: 'ch5-2-expansion' },
      { id: 'down', label: 'Write-Back W_down', kind: '3d', sceneBeat: 'ch5-4-wdown' },
      { id: 'moe', label: 'SwiGLU & MoE', kind: '3d', sceneBeat: 'ch5-5-swiglu-moe' },
    ],
    prose: {
      beginner: [
        'Self-Attention puts the right clues together on the same word—now `"bank"` has both `"bank"` and `"river"` sitting in its numbers. But Attention only blends existing clues; it cannot stop and ask *"So what does this combination mean?"*',
        'That happens next inside the **Feed-Forward Network (MLP)**, where roughly two-thirds of the model\'s learned knowledge lives. Every word steps into this room completely alone:',
        '1. Its numbers expand much wider (4× wider in our miniature model) so hundreds of specialist detector switches can check for specific combinations (like *river + bank + sitting*).',
        '2. A smooth curved gate (**GELU**, or **SwiGLU** in modern models) turns off switches whose conditions aren\'t met and lets matching switches light up.',
        '3. Each switch that lights up writes a learned response note (like *"good next ideas: water, grass, fishing"*) back onto the conveyor belt.',
        '*(In massive modern LLMs, instead of waking up one giant MLP for every word, a **Mixture of Experts (MoE)** router sends each word to only the 2 specialist mini-MLPs it actually needs—giving huge knowledge while staying fast.)*',
      ],
      medium: [
        'Here is why Attention alone can never be an LLM: look at what Attention just did—it only took a **weighted average** of Value vectors. A weighted sum can put `"river"`\'s signal and `"bank"`\'s signal onto the same token, *but a straight linear sum cannot compute an `AND` rule*. It cannot say: *"Boost `\'fishing\'` ONLY when BOTH `\'river\'` AND `\'bank\'` are present together."*',
        'That is why two-thirds of every Transformer block\'s weights live in the **MLP** right after Attention. Every token steps into the MLP completely alone:',
        '1. **Expand 4× wider (`W_up`):** The token\'s `128` numbers fan out into `512` specialist pattern-detector neurons, giving overlapping combinations room to separate cleanly.',
        '2. **Curved Gate (`GELU`):** Without a curved bend, multiplying two matrices back-to-back collapses into one flat linear matrix. **GELU** smoothly shuts off negative/unmatched neurons while letting strong matches blaze through—acting like a soft `AND` gate where only a sparse handful of the `512` neurons fire on any given word.',
        '3. **Write Back (`W_down`):** Each firing neuron multiplies its learned `128`-number response vector and adds it back onto the Residual Highway. In effect, the MLP works like a giant associative memory: `W_up` checks whether a pattern is present, `GELU` decides if it crossed the threshold, and `W_down` writes the learned consequence onto the stream.',
        'Modern frontier models upgrade this booth with **SwiGLU** (adding a second multiplicative "dimmer switch" matrix for sharper control) and **Sparse Mixture of Experts (MoE)**—splitting one giant MLP into dozens of smaller specialist MLPs behind a learned **Router** so each word only wakes up the `2` specialists it needs, delivering trillion-parameter knowledge at a fraction of the compute cost.',
      ],
      advanced: [
        'Self-Attention only computes weighted linear sums of existing vectors. A linear sum can move `"river"`\'s aquatic features onto `"bank"`\'s residual vector, but it cannot evaluate a non-linear conjunction—an `AND` gate that fires *only* when both `"river"` and `"bank"` co-occur.',
        'That non-linear computation is performed by the **Feed-Forward Network (MLP)**, which holds roughly two-thirds of every block\'s parameters and operates strictly on each token in isolation. After $\\text{Norm}_2(U_l)$, $W_{\\text{up}}$ expands each token $4\\times$ wider ($128 \\to 512$), a smooth non-linear activation gates the hidden units, and $W_{\\text{down}}$ projects back to $d_{\\text{model}}$:',
        '$$\\text{MLP}(u) = \\text{GELU}(u W_{\\text{up}}^\\top) W_{\\text{down}}^\\top = \\sum_{m=1}^{d_{\\text{mlp}}} \\text{GELU}(k_m^\\top u)\\, v_m$$',
        'Written as a sum over its hidden neurons, the MLP reveals itself as a **distributed key-value memory**: each row $k_m$ of $W_{\\text{up}}$ defines a hyperplane detector checking whether a composite pattern is now superposed in $u$; **GELU** smoothly suppresses negative/weak matches (creating sparse activation and preventing linear collapse); and each surviving neuron scales its corresponding column $v_m$ of $W_{\\text{down}}$ to write a learned predictive update back onto the residual stream.',
        'Frontier LLMs extend this exact mechanism in two ways:',
        '- **SwiGLU Gated FFN:** Replaces plain GELU with a multiplicative gate, $(\\text{SiLU}(u W_{\\text{gate}}^\\top) \\odot (u W_{\\text{up}}^\\top)) W_{\\text{down}}^\\top$, giving sharper per-neuron control per FLOP.',
        '- **Sparse Mixture of Experts (MoE):** Replaces one massive dense FFN with $E$ smaller specialist FFNs ($8$ to $256+$) behind a learned linear **Router**. Each token activates only its Top-$k$ experts (e.g., 2 of 16), allowing a trillion-parameter model to hold enormous factual capacity while executing only a small fraction of its weights per token.',
      ],
    },
  },
  {
    id: 9,
    part: 'II',
    partTitle: 'The Transformer Stack',
    pipelineLabel: 'STACKED N LAYERS → LOGIT LENS',
    title: 'Depth & Iterative Refinement',
    shortTitle: 'Depth & Logit Lens',
    views: [
      { id: 'lens', label: '4-Block Logit Lens', kind: '3d', sceneBeat: 'ch6-1-logit-lens' },
      { id: 'full', label: 'Full 4-Block Cutaway', kind: '3d', sceneBeat: 'ch8-5-capstone' },
    ],
    prose: {
      beginner: [
        'One round of Attention plus MLP can only connect simple, direct clues. By stacking these layers one after another, the model builds understanding step by step: early layers recognize basic phrases, middle layers connect pronouns and plot points across sentences, and final layers line up the exact right tone and next word. Because the conveyor belt stays in the same format throughout, we can even peek after each layer (the **Logit Lens**) and watch a blurry early hunch sharpen into a confident prediction.',
      ],
      medium: [
        'One Attention + MLP block can only make one hop of reasoning. Stacking `4` (or `100`) blocks lets the model chain clues together: early blocks handle local phrases and grammar, middle blocks link `"He"` back to `"Max"` and `"red ball"`, and deep blocks steer the final vector directly toward plausible next words. Because every block writes in the exact same `128`-number language, we can sneak a peek after each block—called the **Logit Lens**—and literally watch the model\'s best guess sharpen from a vague hunch in Block 0 into a confident prediction by Block 3.',
      ],
      advanced: [
        'A single Attention + MLP block can perform only one hop of context gathering and one round of non-linear deduction. Stacking $N$ blocks allows multi-hop reasoning: Block 0 may resolve bigrams and local phrases, Block 1 links `"He"` back to `"Max"`, Block 2 combines `"Max"` with `"dog"` and `"red ball"`, and Block 3 rotates the final vector directly toward plausible story verbs. Because every intermediate residual state $H_l$ shares the same coordinate basis, projecting any intermediate layer directly through $\\text{LN}_f$ and the output head (**the Logit Lens**) lets us observe the model\'s internal prediction sharpening layer by layer.',
      ],
    },
  },
  {
    id: 10,
    part: 'III',
    partTitle: 'Leaving the Machine',
    pipelineLabel: 'FINAL NORM → LM HEAD → LOGITS',
    title: 'Final Normalization & LM Head (Logits)',
    shortTitle: 'LM Head & Logits',
    views: [
      { id: 'unembed', label: '512 Raw Logits', kind: '3d', sceneBeat: 'ch6-2-unembed' },
    ],
    prose: {
      beginner: [
        'Once the final layer finishes, the model has packed everything it understood about your entire prompt into the numbers sitting on the very last word\'s slot. Part III turns those numbers back into English—one token at a time.',
        'Because each layer only leveled its side branches, one **Final Norm** steadies the main conveyor belt right at the exit.',
        'Next, the **LM Head** compares that final list of numbers against every single token in the model\'s dictionary (often reusing the exact same coordinate book from Part I). Tokens whose directions match well earn high positive scores; mismatches earn negative scores. Those raw scores across the whole dictionary are called **Logits**. Up to this exact moment, the neural network is **100% predictable**: the same input always produces the exact same logits.',
      ],
      medium: [
        'Through all `N` blocks, everything has been continuous geometry inside `128` dimensions. Part III converts that final vector back into human words and loops the machine to write full replies.',
        'Because Pre-Norm only leveled the side branches inside each block, the main Residual Highway itself has been accumulating sums since Layer 0. One **Final Norm (`ln_f`)** steadies the final token\'s vector right before the exit.',
        'Next, the **LM Head (Unembedding)** compares that final `128`-number vector against all `512` word vectors in the dictionary (reusing the exact same `wte` table from Part I via weight tying). Every vocabulary token gets a raw signed compatibility score called a **Logit**—high positive scores for words pointing the same way, negative scores for mismatches. Crucially, up to this exact list of `512` logits, the entire neural network is **100% deterministic**: the same input always yields the exact same logits.',
      ],
      advanced: [
        'Up through the final Transformer block, everything has been continuous linear algebra inside $\\mathbb{R}^{d_{\\text{model}}}$. Part III translates the final vector back into discrete human language—and closes the feedback loop that generates entire paragraphs.',
        'Because Pre-LN blocks only normalize their side branches, the main residual spine $H_N$ has accumulated unnormalized sums across all $N$ layers. One **Final Norm** ($\\text{LN}_f$ or final RMSNorm) standardizes the final token\'s vector $h_{\\text{last}} = H_N[T-1]$.',
        'Next, the **LM Head (Unembedding Matrix)** $W_U \\in \\mathbb{R}^{|V| \\times d_{\\text{model}}}$ takes the inner product of $\\text{LN}_f(h_{\\text{last}})$ against every token direction in the vocabulary:',
        '$$z = \\text{LN}_f(h_{\\text{last}}) W_U^\\top \\in \\mathbb{R}^{|V|}$$',
        'In weight-tied models (including our specimen), $W_U = W_E$: the exact same geometric basis that carried tokens *into* the model at Layer 0 reads predictions *out* at Layer $N$. The resulting $|V|$ unbounded real numbers are **Logits**—raw compatibility scores before normalization. Up to this exact vector $z$, the neural network is **100% deterministic**.',
      ],
    },
  },
  {
    id: 11,
    part: 'III',
    partTitle: 'Leaving the Machine',
    pipelineLabel: 'LOGIT PROCESSORS / SOFTMAX',
    title: 'Logit Processors & Temperature-Scaled Softmax',
    shortTitle: 'Logit Processors',
    formulaBeat: 'ch6-3-temperature',
    views: [
      { id: 'proc', label: 'Logit Processors Lab', kind: 'runtime2d', runtimeLab: 'logit-processors' },
      { id: 'temp3d', label: 'Temperature 3D', kind: '3d', sceneBeat: 'ch6-3-temperature' },
    ],
    prose: {
      beginner: [
        'Before picking a word, the app can apply **Logit Processors**—clean guardrails that tweak the raw scores, such as nudging down words the model keeps repeating, or blocking illegal characters when you ask for strict JSON format.',
        'Next, **Softmax** converts those scores into clean probabilities adding up to 100%, tuned by a single dial called **Temperature**. Low temperature makes the top choice dominate (safe, focused, predictable); high temperature evens out the choices so runner-up words have a better shot (more creative, but riskier).',
      ],
      medium: [
        'Before turning logits into probabilities, real LLM runtimes run an optional pipeline of **Logit Processors** that edit the raw scores directly:',
        '- **Repetition & Presence Penalties** nudge down words the model has already overused so it doesn\'t get stuck in a loop.',
        '- **Structured Output / Grammar Constraints** force valid JSON or tool-call syntax by overwriting every illegal next token\'s logit with `-∞` so it can never be picked.',
        'The processed logits then pass through **Temperature-Scaled Softmax**, which divides every score by **Temperature (`tau`)** before converting them into percentages summing to `100%`. Low temperature (`0.2`) sharpens the leader so the model plays it safe; high temperature (`1.5`) flattens the bars so creative runners-up get picked more often.',
      ],
      advanced: [
        'Before converting logits into probabilities, production runtimes pass $z$ through an ordered chain of **Logit Processors**—deterministic hooks that reshape the raw scores:',
        '- **Repetition & Presence Penalties** dampen logits of tokens that have already appeared frequently in the context to prevent degenerate looping.',
        '- **Grammar / Constrained Decoding** enforces strict schemas (like valid JSON or tool-call syntax) by masking out every token that would violate the active grammar state with $-\\infty$.',
        'The processed logits then enter **Temperature-Scaled Softmax**:',
        '$$P_\\tau(v) = \\frac{\\exp(z_v / \\tau)}{\\sum_{u=1}^{|V|} \\exp(z_u / \\tau)}$$',
        'Temperature $\\tau \\gt 0$ modulates distribution entropy without altering token rank order: as $\\tau \\to 0$, probability concentrates onto the single argmax token; as $\\tau \\gt 1$, the distribution flattens, increasing diversity and risk of drift.',
      ],
    },
  },
  {
    id: 12,
    part: 'III',
    partTitle: 'Leaving the Machine',
    pipelineLabel: 'SAMPLING ENGINE → TOKEN SELECTION → STOP/EOS',
    title: 'Sampling Engine, Token Selection, & Stop/EOS Check',
    shortTitle: 'Sampling & Stop',
    views: [
      { id: 'nuc', label: 'Top-k / Top-p Cutoff', kind: '3d', sceneBeat: 'ch6-4-nucleus' },
    ],
    prose: {
      beginner: [
        'Even with sensible scores, hundreds of bizarre, off-topic words still keep tiny leftover chances. To keep the model from randomly picking nonsense, the **Sampling Engine** trims away that noisy tail—keeping only the top `k` words (**Top-k**) or the smallest leading group adding up to `p%` (**Top-p**)—before rolling the dice to select **one winning Token ID**.',
        'Immediately, a **Stop / EOS Check** asks: *Did the model pick a stop sign (end of reply), or hit the maximum length?* If yes, the reply is complete. If not, the loop begins.',
      ],
      medium: [
        'Even at a healthy temperature, Softmax leaves tiny `0.01%` chances on hundreds of bizarre, off-topic words. Roll the dice enough times and a story about a dog could suddenly print `"umbrella"`. The **Sampling Engine** trims off that noisy tail before rolling the dice:',
        '- **Greedy:** Always picks the #1 highest bar (zero randomness).',
        '- **Top-k:** Keeps only the `k` tallest bars and zeroes out the rest.',
        '- **Top-p (Nucleus):** Keeps only the smallest leading group of words whose probabilities add up to `p` (like `90%`)—automatically staying narrow when the model is confident and widening when many continuations make sense.',
        '- **Min-p:** Drops any token whose probability falls below a set fraction of the top token\'s score.',
        'After renormalizing the surviving pool to `100%`, **Token Selection** rolls the dice and picks one winning Token ID. Immediately, the **Stop / EOS Check** asks: *Did the model emit a stop token (like `<|eos|>` or `<|eot|>`), hit a stop phrase, or reach the max length?* If yes, generation finishes. If not, the loop fires.',
      ],
      advanced: [
        'Even at moderate temperature, Softmax assigns tiny non-zero probability to thousands of off-topic tail tokens. Sampling them once can derail an entire generation. The **Sampling Engine** truncates this noisy tail before drawing a token:',
        '- **Greedy Decoding:** Always picks $\\arg\\max_v P(v)$ (zero randomness).',
        '- **Top-$k$ Filtering:** Retains only the $k$ highest-probability tokens.',
        '- **Top-$p$ (Nucleus Sampling):** Dynamically retains the smallest prefix of top tokens whose cumulative probability reaches $p$ (e.g., $0.90$), adapting pool size to the model\'s certainty.',
        '- **Min-$p$ Filtering:** Drops any token whose probability falls below a fixed fraction of the top token\'s probability.',
        'The surviving candidates are renormalized to sum to $1.0$, and **Token Selection** draws one discrete token ID $x_T$ from that distribution. The runtime immediately runs a **Stop / EOS Check**: if $x_T$ matches a designated end-of-sequence token (`<|eos|>`, `<|eot|>`), a user-configured stop string, or the maximum generation budget, the loop terminates. Otherwise, it continues.',
      ],
    },
  },
  {
    id: 13,
    part: 'III',
    partTitle: 'Leaving the Machine',
    pipelineLabel: 'APPEND TOKEN → LOOP (PREFILL / DECODE + KV CACHE)',
    title: 'Autoregressive Loop, KV Cache, & Quantization',
    shortTitle: 'Loop & KV Cache',
    views: [
      { id: 'loop', label: 'Live +1 Token Loop', kind: '3d', sceneBeat: 'ch6-5-autoregression' },
      { id: 'kv', label: 'Frozen KV Cache', kind: '3d', sceneBeat: 'ch6-6-kv-quant' },
    ],
    prose: {
      beginner: [
        'An LLM never writes a full paragraph in one shot. Whenever the stop check says "keep going," the app **appends the newly chosen token** to the end of the text and loops back into the Transformer stack to predict the next token—repeating until it emits a stop sign.',
        'To keep this loop fast, production servers split generation into two phases:',
        '- **Prefill:** Reading your entire prompt all at once on Pass 1 and saving every word\'s Keys and Values in a scratchpad called the **KV Cache**.',
        '- **Decode:** On every loop after that, earlier words\' Keys and Values never change (because of the Causal Mask), so the server only runs the **1 brand-new token** through the stack and looks up the rest in the KV Cache.',
        'Because generating word-by-word requires reading all of the model\'s weights from memory on every single token, engineers also use **Quantization**—gently rounding weights from bulky 32-bit numbers down to 16-bit, 8-bit, or 4-bit numbers—so models fit in far less memory and stream much faster with barely any loss in quality.',
      ],
      medium: [
        'When generation continues, the runtime **appends the newly chosen token** and loops back into the Transformer stack to predict the next one. An LLM never writes a paragraph in one shot—it writes one token at a time, and every token it picks becomes permanent context for every token after it.',
        'Running the whole prompt from scratch on every new word would be painfully slow. Here is how production engines make it fast by splitting generation into two phases:',
        '- **Prefill (Pass 1):** All `T` prompt tokens run through the stack in parallel at once. At every layer, the engine saves their computed Keys and Values into GPU memory—the **KV Cache**.',
        '- **Decode (Passes 2, 3, ...):** Because the Causal Mask forbids earlier words from ever looking forward at new words, their saved Keys and Values never change! So on every loop, the engine feeds **only the 1 newly generated token** through the stack, comparing its new Query against the frozen KV Cache. That shrinks each new word from quadratic work to linear work.',
        'Because Decode processes one token at a time, the speed bottleneck is how fast the GPU can stream all the model\'s weights and the KV Cache out of memory. That is why **Quantization**—shrinking each weight from 32-bit numbers down to 16-bit (`FP16`, like our `1.65 MB` browser model), 8-bit (`FP8`), or 4-bit (`INT4`)—directly speeds up generation and cuts memory requirements with surprisingly little loss in quality.',
      ],
      advanced: [
        'When the Stop/EOS check passes, the runtime **appends $x_T$** to the sequence and loops back to the Transformer stack to generate $x_{T+1}$.',
        'If the runtime re-ran all $T+1$ tokens from scratch on every loop, generating a 1,000-token reply would waste massive quadratic compute. Here, the causal mask from Part II pays a critical systems dividend. Generation splits into two distinct phases:',
        '- **Prefill (Pass 1):** All $T$ prompt tokens are processed in parallel through the stack. This phase is compute-bound (dense matrix-matrix multiplications). At every layer, the runtime saves the computed Key and Value matrices $K^{(l)}, V^{(l)}$ into GPU memory—the **KV Cache**.',
        '- **Decode (Passes $2, 3, \\dots$):** Because the causal mask prevents past tokens from attending to future tokens, their cached $K$ and $V$ vectors never change. The loop therefore feeds **only the single newly sampled token** $x_T$ (with position ID $p = T$) through the stack. Inside each attention layer, $q_T$ attends against the cached past keys plus its own new key $k_T$, reducing per-step attention from $O(T^2)$ to $O(T)$.',
        'Because Decode processes one token at a time, it is **memory-bandwidth bound**—every generated token must stream all model weights and the KV Cache from GPU memory (HBM). This is why **Quantization** (reducing numeric precision from 32-bit floats to BF16, FP16—as in our 1.65 MB browser model—or FP8 / INT4) is essential: cutting weight bit-width directly multiplies decoding throughput and reduces VRAM footprint with minimal accuracy loss.',
      ],
    },
  },
  {
    id: 14,
    part: 'III',
    partTitle: 'Leaving the Machine',
    pipelineLabel: 'DETOKENIZER → OUTPUT BUFFER → TEXT RENDERER → USER',
    title: 'Detokenization, Output Buffering, & Text Rendering',
    shortTitle: 'Detokenizer & Buffer',
    views: [
      { id: 'buf', label: 'UTF-8 Buffer Lab', kind: 'runtime2d', runtimeLab: 'detokenizer-buffer' },
    ],
    prose: {
      beginner: [
        'As each chosen Token ID comes out of the loop, the **Detokenizer** translates the number back into its text piece from the dictionary.',
        'Because some emojis and non-English characters (like Tamil, Mandarin, or Arabic) get split across two or three separate tokens, an **Output Buffer** briefly holds incomplete pieces until the next token finishes the character cleanly—preventing garbled symbols on screen—before the **Text Renderer** draws the streaming words for you to read.',
      ],
      medium: [
        'As each new Token ID pops out of the loop, the **Detokenizer** looks up its text bytes in the dictionary.',
        'There is one subtle catch that explains why real chat apps need an **Output Buffer**: in modern byte-level BPE, a single emoji or non-English character (like Tamil, Mandarin, or Arabic) is often split across `2` or `3` separate tokens. Printing half of a character immediately produces a broken box glyph. The Output Buffer holds incomplete byte sequences (and partial Markdown formatting or stop-phrase prefixes) until the next token completes a valid character, then flushes clean text to the **Text Renderer** on your screen.',
      ],
      advanced: [
        'As each token ID $x_T$ is emitted (either token-by-token during streaming or upon termination), it passes to the **Detokenizer**, which maps the integer ID back to its byte sequence in vocabulary $V$.',
        'Modern byte-level BPE introduces a subtle engineering constraint: a single multi-byte UTF-8 character—such as an emoji or a non-Latin script character (Tamil, Mandarin, Arabic)—is frequently split across 2 or 3 consecutive tokens. Flushing an incomplete byte sequence directly to the screen produces corrupted replacement glyphs (`\uFFFD`). The **Output Buffer** solves this by holding trailing incomplete UTF-8 byte sequences (and optionally partial Markdown syntax or stop-sequence prefixes) until the next token completes a valid Unicode codepoint. Once valid text is assembled, the **Text Renderer** incrementally updates the user\'s interface—completing the round trip from user prompt to streaming answer.',
      ],
    },
  },
  {
    id: 15,
    part: 'IV',
    partTitle: 'Offline Training & Alignment',
    pipelineLabel: 'OFFLINE: PRE-TRAINING, LOSS, BACKPROP & ADAMW',
    title: 'Pre-Training: Loss, Backpropagation, & AdamW',
    shortTitle: 'Pre-Training & Backprop',
    formulaBeat: 'ch7-3-manual-backprop',
    views: [
      { id: 'val3d', label: 'Real Loss Valley', kind: '3d', sceneBeat: 'ch7-3-manual-backprop' },
      { id: 'chain2d', label: '2-Layer Chain Rule', kind: 'precision2d', sceneBeat: 'ch7-3-manual-backprop' },
      { id: 'replay', label: 'Training Replay', kind: '3d', sceneBeat: 'ch7-4-training-replay' },
      { id: 'ce', label: 'Per-Token Loss', kind: '3d', sceneBeat: 'ch7-2-cross-entropy' },
      { id: 'hal', label: 'Hallucination Lab', kind: '3d', sceneBeat: 'ch7-5-hallucination' },
    ],
    prose: {
      beginner: [
        'Nothing in Parts I–III ever changes the model\'s numbers; while you are chatting, every weight is completely frozen. All of that knowledge was shaped beforehand during offline training.',
        'Nobody hand-programs grammar rules or facts into an LLM. When a model is first created (Step 0), every one of its weights—862,464 in our miniature model, or hundreds of billions in frontier AI—starts as pure random static, so it outputs complete gibberish.',
        'During **Pre-Training**, the model reads massive collections of text and constantly tries to guess the next token. Each guess is graded by a **Loss** score (big mistakes get steep penalties). **Backpropagation** then traces that error backward through every layer to figure out which direction each weight should move to shrink the mistake, and an optimizer (**AdamW**) gives every weight a tiny nudge downhill. Repeat that cycle across billions or trillions of words, and grammar, story patterns, and world facts gradually organize themselves inside the weights. This also explains **hallucinations**: the model learned to predict plausible text continuations, not to verify facts against a built-in truth ledger.',
      ],
      medium: [
        'Nothing in the runtime loop above ever changes a single weight—during chat, all parameters are completely frozen. Every pattern in `wte`, every pronoun-tracking attention head, and every factual memory in the MLPs is built offline across two training stages.',
        'At Step 0, all `862,464` weights (or a trillion in a frontier model) start as tiny random static. The model assigns roughly equal chance to every token in its dictionary and outputs pure gibberish.',
        'During **Pre-Training**, the model reads huge collections of text in parallel windows. Thanks to the Causal Mask, one forward pass grades the model\'s next-token guess at *every* position in the window at once using **Cross-Entropy Loss**: giving the true next word a `90%` chance earns a tiny penalty, while giving it a `1%` chance incurs a massive penalty. (**Perplexity** translates that average loss into how many equally likely words the model is effectively torn between.)',
        'Then **Backpropagation** works backward from the loss using the calculus chain rule, measuring for every single weight in the network: *"If I nudge this number slightly up or down, does the mistake shrink?"* The **AdamW** optimizer takes all those slopes—smoothing them with momentum and careful step-size scaling—and nudges every weight slightly downhill. Repeat that cycle across billions or trillions of words, and grammar, story structure, and world facts self-organize inside the weights. This also explains **hallucination**: pretraining rewards plausible next-word continuation from the training data, not checking a built-in database of verified facts.',
      ],
      advanced: [
        'Nothing in Parts I–III ever modifies a single weight; at inference time, all parameters are frozen. Every geometric cluster in $W_E$, every pronoun-tracking head in $W_Q/W_K$, and every factual memory in $W_{\\text{up}}/W_{\\text{down}}$ is sculpted offline across two major training phases.',
        'At Step 0, all model weights $\\theta$ are initialized to small random Gaussian noise, producing near-uniform logits with initial loss $\\mathcal{L} \\approx \\ln \\vert{}V\\vert{}$ (roughly $6.24$ for our 512-token model—blind guessing).',
        'During **Pre-Training**, the model ingests massive corpora of text in parallel windows of length $T$. Thanks to the causal mask, one forward pass simultaneously predicts $x_{t+1}$ from $x_{\\le t}$ at every position $t \\in \\{0, \\dots, T-2\\}$ (teacher forcing). Prediction error is graded by **Cross-Entropy Loss**:',
        '$$\\mathcal{L}(\\theta) = -\\frac{1}{T-1}\\sum_{t=0}^{T-2} \\log P_\\theta(x_{t+1} \\mid x_{\\le t})$$',
        'Confident wrong guesses incur an exponential penalty; $\\exp(\\mathcal{L})$ is **Perplexity**, the model\'s effective branching factor of uncertainty.',
        '**Backpropagation** then applies reverse-mode automatic differentiation (the calculus chain rule) backward from the scalar loss $\\mathcal{L}$ through every Softmax, matrix multiplication, GELU/SwiGLU gate, and residual addition to compute the exact partial derivative $\\frac{\\partial \\mathcal{L}}{\\partial w}$ for every single parameter in the network in one backward pass. The **AdamW** optimizer maintains moving averages of each weight\'s gradient (momentum) and squared gradient (adaptive step size), applies decoupled weight decay and gradient-norm clipping, and nudges all parameters slightly downhill along a warmup-and-cosine learning-rate schedule. Repeated across billions or trillions of tokens, next-token prediction forces the model to compress grammar, syntax, world facts, and reasoning patterns directly into its weights—while also explaining **hallucination**: pretraining optimizes plausible corpus continuation, not an explicit internal truth database.',
      ],
    },
  },
  {
    id: 16,
    part: 'IV',
    partTitle: 'Offline Training & Alignment',
    pipelineLabel: 'OFFLINE: SCALING LAWS & CAUSAL ABLATION',
    title: 'Scaling Laws, Frontier Diff, & Surgical Ablation',
    shortTitle: 'Scaling & Ablation',
    views: [
      { id: 'scale', label: 'Scale Cathedral', kind: '3d', sceneBeat: 'ch8-2-scale' },
      { id: 'abl', label: 'Surgical Ablation', kind: '3d', sceneBeat: 'ch8-1-ablation' },
      { id: 'diff', label: 'Frontier Diff', kind: '3d', sceneBeat: 'ch8-3-frontier-diff' },
    ],
    prose: {
      beginner: [
        'Researchers discovered that when you grow three ingredients together—the number of weights, the amount of training text, and computing power—the model\'s mistakes drop smoothly and predictably along **Scaling Laws**. Our miniature browser model runs on the exact same core design as the world\'s largest AI systems, just shrunk more than a million times so you can inspect every gear. Scaling that exact same engine up unlocks abilities—coding, broad knowledge, and complex problem solving—that a tiny model simply does not have room to hold.',
      ],
      medium: [
        'Research into **Scaling Laws** revealed a striking pattern: when you scale up model parameters, training data, and compute together in balance, Cross-Entropy Loss drops smoothly and predictably across millions of times in size. While our `862,464`-parameter miniature Transformer runs on the exact same core heartbeat as a trillion-parameter frontier model, massive scale unlocks abilities—coding, broad factual recall, multi-language fluency, and in-context problem solving—that a tiny model simply lacks the capacity to hold.',
      ],
      advanced: [
        'Empirical **Scaling Laws** (Kaplan et al.; Chinchilla) show that pretraining cross-entropy loss falls as a predictable power law when model parameters $N$, training tokens $D$, and compute $C \\approx 6ND$ scale together:',
        '$$\\mathcal{L}(N, D) \\approx E + \\frac{A}{N^\\alpha} + \\frac{B}{D^\\beta}$$',
        'While our 862,464-parameter miniature Transformer executes the exact same mathematical core as a trillion-parameter frontier model, smooth reductions in cross-entropy loss across six orders of magnitude in scale unlock qualitative capabilities—broad factual recall, multi-language fluency, software engineering, and in-context learning—that finite miniature capacity physically cannot represent.',
      ],
    },
  },
  {
    id: 17,
    part: 'IV',
    partTitle: 'Offline Training & Alignment',
    pipelineLabel: 'OFFLINE: POST-TRAINING (SFT, RLHF & REASONING RL)',
    title: 'Post-Training: SFT, RLHF/DPO, & Reasoning RL',
    shortTitle: 'Post-Training',
    views: [
      { id: 'post2d', label: 'Behavior Comparator', kind: 'precision2d', sceneBeat: 'ch8-4-post-training' },
    ],
    prose: {
      beginner: [
        'Even after reading the internet, a freshly pretrained model is still just a raw text completer. **Post-Training** refines the exact same weights—without changing the machine\'s design—in three final steps:',
        '1. **Supervised Fine-Tuning (SFT):** Shows the model thousands of clear Q&A conversations formatted with the **Chat Template** from Step 1, teaching it how to follow instructions and converse naturally.',
        '2. **Preference Alignment (RLHF / DPO):** Uses examples of better vs. worse replies to steer the model toward being helpful, honest, and safe.',
        '3. **Reasoning RL:** Rewards the model on checkable problems (like math and coding) for spending extra loop steps thinking through a problem step-by-step before giving its final answer.',
      ],
      medium: [
        'Even at a trillion parameters, a freshly pretrained "base model" is still just an untamed document completer. **Post-Training** reshapes the exact same weights—without changing the architecture—across three stages:',
        '1. **Supervised Fine-Tuning (SFT):** Trains the model on thousands of high-quality example conversations wrapped in the **Chat Template** from Section 1, teaching it how to answer questions, follow instructions, and call tools.',
        '2. **Preference Alignment (RLHF / DPO):** Shows the model pairs of good vs. bad answers ranked by humans or AI judges, nudging it toward helpful, honest, safe replies while keeping it anchored close to its fluent pretrained language.',
        '3. **Reasoning RL:** Uses reinforcement learning on verifiable problems (math, logic, code tests) to reward the model for spending extra autoregressive tokens thinking step-by-step inside a scratchpad (`<think> ... </think>`) to check its own work before giving a final answer.',
      ],
      advanced: [
        'A finished pretrained "base model" has absorbed vast language structure, yet remains an untamed document completer. **Post-Training** updates the *exact same Transformer weights* without altering the architecture to shape the model into a calibrated, helpful assistant:',
        '1. **Supervised Fine-Tuning (SFT):** Trains the model with standard cross-entropy loss on curated multi-turn dialogues formatted with the **Chat Template** from Section 1, teaching instruction following, tone, and tool calling.',
        '2. **Preference Alignment (RLHF / DPO):** Uses human or AI preference pairs (chosen vs. rejected replies) to optimize the model\'s policy $\\pi_\\theta(y \\mid x)$ toward helpfulness, honesty, and safety while applying a KL-divergence penalty $\\beta \\, D_{\\text{KL}}(\\pi_\\theta \\,\\Vert{}\\, \\pi_{\\text{ref}})$ so the model does not drift away from its pretrained language fluency.',
        '3. **Verifiable-Reward Reasoning RL:** Trains the model via reinforcement learning on domains with objective verifiers (mathematics, formal logic, code unit tests), rewarding the model for spending extra autoregressive decode tokens inside a thinking trace (`<think> ... </think>`) to plan, catch its own errors, and verify answers before emitting its final response.',
      ],
    },
  },
];

export function getSection(id: number): PipelineSection {
  return PIPELINE_SECTIONS.find((s) => s.id === id) ?? PIPELINE_SECTIONS[0];
}
