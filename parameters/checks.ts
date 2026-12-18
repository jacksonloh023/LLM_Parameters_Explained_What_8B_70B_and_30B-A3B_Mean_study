import { decoderCount, drawToken, idealWeightBytes, kvBytesPerToken, llama3Eight, llama3Seventy, nucleus,
  temperatureDistribution } from "./parameters.js";

function check(condition: boolean, description: string): void {
  if (!condition) throw new Error(`Failed: ${description}`);
}

const count = decoderCount(llama3Eight);
check(count.matrixTotal === 8_029_995_008, "reconstruct the Llama 3 8B matrix count");
check(decoderCount(llama3Seventy).matrixTotal === 70_552_387_584, "reconstruct the Llama 3 70B matrix count");
const tied = decoderCount({ ...llama3Eight, tiedEmbeddings: true });
check(count.matrixTotal - tied.matrixTotal === 525_336_576, "count a tied matrix once");
check(idealWeightBytes(70e9, 4) === 35e9, "use half a byte per ideal 4-bit weight");
check(kvBytesPerToken(32, 8, 128, 2) === 131_072, "count both K and V");
check(kvBytesPerToken(80, 8, 128, 2) === 327_680, "use the 70B layer count");

const tokens = ["review", "retake", "defer", "escalate"];
const scores = [3, 2, 1, 0];
const atOne = temperatureDistribution(tokens, scores, 1);
const total = atOne.reduce((sum, item) => sum + item.probability, 0);
check(Math.abs(total - 1) < 1e-12, "normalize logits into probabilities");
check(temperatureDistribution(tokens, scores, 0.5)[0].probability > atOne[0].probability,
  "lower temperature sharpens the distribution");
check(temperatureDistribution(tokens, [10003, 10002, 10001, 10000], 1)[0].probability ===
  atOne[0].probability, "large common shifts preserve a stable softmax");

const retained = nucleus(atOne, 0.85);
check(retained.map((item) => item.token).join(",") === "review,retake", "keep the crossing token");
check(Math.abs(retained[0].probability - 0.73105857863) < 1e-10, "renormalize survivors");
check(nucleus(atOne, 1).length === 4, "p=1 retains the full distribution");
check(drawToken(retained, 0.70) === "review" && drawToken(retained, 0.75) === "retake",
  "interpret cumulative draws on both sides of the boundary");

let zeroRejected = false;
try {
  temperatureDistribution(tokens, scores, 0);
} catch (error) {
  zeroRejected = error instanceof RangeError;
}
check(zeroRejected, "reject division by zero with a clear error");
console.log("14 parameter, memory, and sampling checks passed.");
