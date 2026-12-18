export interface DecoderShape {
  layers: number;
  hidden: number;
  ffn: number;
  vocab: number;
  queryHeads: number;
  kvHeads: number;
  headDim: number;
  tiedEmbeddings: boolean;
}

export const llama3Eight: DecoderShape = {
  layers: 32, hidden: 4096, ffn: 14336, vocab: 128256,
  queryHeads: 32, kvHeads: 8, headDim: 128, tiedEmbeddings: false,
};

export const llama3Seventy: DecoderShape = {
  layers: 80, hidden: 8192, ffn: 28672, vocab: 128256,
  queryHeads: 64, kvHeads: 8, headDim: 128, tiedEmbeddings: false,
};

export function decoderCount(shape: DecoderShape) {
  const { layers, hidden, ffn, vocab, queryHeads, kvHeads, headDim, tiedEmbeddings } = shape;
  const queryWidth = queryHeads * headDim;
  const kvWidth = kvHeads * headDim;
  // Q and O use the query width. K and V use the narrower KV width.
  const attention = 2 * hidden * queryWidth + 2 * hidden * kvWidth;
  // Gate and up project out. Down projects back. Count each matrix once.
  const feedForward = 3 * hidden * ffn;
  const tokenMatrices = vocab * hidden * (tiedEmbeddings ? 1 : 2);
  return { attention, feedForward, tokenMatrices,
    matrixTotal: layers * (attention + feedForward) + tokenMatrices };
}

export function idealWeightBytes(parameters: number, bitsPerWeight: number): number {
  return parameters * bitsPerWeight / 8;
}

export function kvBytesPerToken(layers: number, kvHeads: number, headDim: number,
  bytesPerElement: number): number {
  return 2 * layers * kvHeads * headDim * bytesPerElement;
}

export interface Outcome {
  token: string;
  probability: number;
}

export function temperatureDistribution(tokens: readonly string[], logits: readonly number[],
  temperature: number): Outcome[] {
  if (!Number.isFinite(temperature) || temperature <= 0) {
    throw new RangeError("Temperature must be positive; use an explicit greedy rule for T=0.");
  }
  if (tokens.length === 0 || tokens.length !== logits.length ||
      logits.some((value) => !Number.isFinite(value))) {
    throw new RangeError("Provide one finite logit per token.");
  }
  const maximum = logits.reduce((largest, value) => Math.max(largest, value));
  // Subtracting a common constant preserves softmax and prevents exp overflow.
  const weights = logits.map((value) => Math.exp((value - maximum) / temperature));
  const total = weights.reduce((sum, value) => sum + value, 0);
  return tokens.map((token, index) => ({ token, probability: weights[index] / total }));
}

export function nucleus(distribution: readonly Outcome[], p: number): Outcome[] {
  if (!(p > 0 && p <= 1) || distribution.length === 0) {
    throw new RangeError("Provide a distribution and a top-p threshold in (0, 1].");
  }
  // Modern JavaScript sort is stable, so ties preserve original token order.
  const ranked = [...distribution].sort((left, right) => right.probability - left.probability);
  if (p === 1) return ranked;

  const kept: Outcome[] = [];
  let mass = 0;
  for (const item of ranked) {
    kept.push(item);
    mass += item.probability;
    if (mass >= p) break;
  }
  return kept.map(({ token, probability }) => ({ token, probability: probability / mass }));
}

export function drawToken(distribution: readonly Outcome[], draw: number): string {
  if (!(draw >= 0 && draw < 1) || distribution.length === 0) {
    throw new RangeError("Provide a distribution and a draw in [0, 1).");
  }
  let cumulative = 0;
  for (const item of distribution) {
    cumulative += item.probability;
    if (draw < cumulative) return item.token;
  }
  // For a normalized distribution, only floating-point rounding can get here.
  return distribution[distribution.length - 1].token;
}
