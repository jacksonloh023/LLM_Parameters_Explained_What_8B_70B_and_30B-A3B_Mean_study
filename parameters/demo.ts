import { decoderCount, drawToken, idealWeightBytes, kvBytesPerToken, llama3Eight, llama3Seventy, nucleus,
  temperatureDistribution, type Outcome } from "./parameters.js";

const tokens = ["review", "retake", "defer", "escalate"];
const logits = [3, 2, 1, 0];

function display(distribution: readonly Outcome[]): string {
  return distribution.map(({ token, probability }) =>
    `${token} ${(100 * probability).toFixed(2)}%`).join(" | ");
}

console.log(`8B reconstruction (matrices): ${decoderCount(llama3Eight).matrixTotal}`);
console.log(`70B reconstruction (matrices): ${decoderCount(llama3Seventy).matrixTotal}`);
for (const countB of [8, 70, 30.5]) {
  const sizes = [16, 8, 4].map((bits) =>
    (idealWeightBytes(countB * 1e9, bits) / 1e9).toFixed(2));
  console.log(`${countB}B ideal weights, 16/8/4 bit (GB): ${sizes.join(" / ")}`);
}
const gib = 2 ** 30;
for (const [label, { layers, kvHeads, headDim }] of [["8B", llama3Eight], ["70B", llama3Seventy]] as const) {
  const perToken = kvBytesPerToken(layers, kvHeads, headDim, 2);
  console.log(`${label} KV at 8192 / 131072 tokens (GiB): ${perToken * 8192 / gib} / ${perToken * 131072 / gib}`);
}
for (const temperature of [0.5, 1, 2]) {
  console.log(`T=${temperature}: ${display(temperatureDistribution(tokens, logits, temperature))}`);
}
const retained = nucleus(temperatureDistribution(tokens, logits, 1), 0.85);
console.log(`T=1, p=0.85: ${display(retained)}`);
console.log(`Draw 0.75: ${drawToken(retained, 0.75)}`);
