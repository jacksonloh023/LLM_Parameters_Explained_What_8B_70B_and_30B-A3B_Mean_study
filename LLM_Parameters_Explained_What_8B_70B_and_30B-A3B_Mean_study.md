# LLM Parameters Explained — 8B, 70B, MoE, Memory, and Sampling

This independent write-up is intended for personal study and non-commercial use only.

Compare dense 8B and 70B models, read mixture-of-experts (MoE) labels such as 30B-A3B, and estimate how much memory inference will need. The runnable TypeScript lab uses architecture dimensions to count weights and fixed logits to show exactly how temperature and top-p change the next-token distribution.

**Source article.** Vaibhav Mehra, *LLM Parameters Explained: What 8B, 70B and 30B-A3B Mean*, published December 14, 2026. Accessed December 18, 2026, from the complete public DataCamp edition, including its figures’ captions, code examples, and FAQs. The app route was unavailable to the web reader. The public edition is the source used here. [Public DataCamp article][datacamp], [original app link][datacamp-app]

**Revised and checked December 18, 2026.** The TypeScript lab ran on Windows x64 (build 10.0.26300), PowerShell 7.6.9, Node.js 24.21.0, npm 12.2.3, and TypeScript 5.9.3. The lab runs calculations and samples fixed scores locally. Real model inference was not tested.

## Contents

- [Read the model label](#read-the-model-label)
- [Count parameters and follow a token](#count-parameters-and-follow-a-token)
- [Estimate inference memory](#estimate-inference-memory)
- [Choose the next token](#choose-the-next-token)
- [Set up the local lab](#set-up-the-local-lab)
- [Run the parameters and sampling lab](#run-the-parameters-and-sampling-lab)
- [Troubleshoot the calculations](#troubleshoot-the-calculations)
- [Exercises](#exercises)
- [Execution evidence](#execution-evidence)
- [Glossary](#glossary)
- [References and license notes](#references-and-license-notes)

## Read the model label

Suppose you have to choose an open language model for a workstation. A model card shows 8B, another 70B, and a third 30B-A3B. The label helps answer two planning questions. How large is the collection of learned numbers, and how much of it participates in processing a token? A separate choice is how the server selects a token from the scores it computes. Confusing these questions can lead you to buy hardware based on the active count or expect a sampling change to repair a model’s factual errors.

DataCamp starts from Mehra’s reported experience of a 30B-class mixture-of-experts model running faster than an 8B model on his RTX 3090 Ti. It explains how learned numbers are counted, compares architectures, estimates weights and cache memory, and demonstrates temperature and top-p with four candidate continuations. The hardware observation is a report about that setup. The arithmetic labs below reproduce concepts with new examples and give no measured throughput claim. [DataCamp][datacamp]

| Label or setting | What it measures | How to use it |
|---|---|---|
| 8B, 70B | Roughly 8 or 70 billion learned scalars | Estimate weight storage and check the model card for the actual count |
| 30B-A3B | Rough total and active parameter counts for this naming convention | Use the total to estimate the stored weights and the active subset to reason about sparse compute |
| 128K context | Length measured in tokens, the units a tokenizer emits | Check the exact release, its configured limit, and your workload’s cache budget |
| 1.4T training tokens | Number of token positions processed during a training run | Compare training scale with the data, objective, and compute regime in mind |
| Temperature, top-p | Request-time controls on a decoding distribution | Inspect model support and compare outputs on representative prompts |

A **parameter** is an individual learned scalar in a tensor, a multidimensional array. A weight is a learned multiplier in a transformation. Some architectures also learn additive offsets called biases. A **hyperparameter** is a training or architecture choice such as learning rate or layer count. A **token** is a tokenizer’s unit, such as part of a word, a delimiter, or a special marker. The checkpoint is a saved set of model tensors. With a fixed checkpoint, ordinary **inference**, or running the trained model, reads those numbers as it processes tokens. Training or fine-tuning updates parameters. Request-time decoding settings act on the scores produced at inference. [DataCamp][datacamp], [Meta architecture][meta-paper], [Transformers generation][generation]

Parameter count can help shortlist models. Selection still depends on behavior on your work. Hoffmann and colleagues reported that Chinchilla, a 70B model trained on 1.4 trillion tokens, outperformed Gopher on their evaluations at comparable training compute. The ratio in that experiment was about 20 training tokens per parameter. It belongs to a particular compute allocation study. Training data quality, task mix, post-training, and deployment costs can justify another ratio. Test candidates with the prompts and constraints you actually have. [Chinchilla paper][chinchilla]

## Count parameters and follow a token

A decoder-only transformer takes a sequence of token IDs. Its **embedding** table maps each ID to a learned vector, a list of numbers. A layer’s **attention** reads context through three projections named query, key, and value. Queries and keys determine how strongly positions attend to one another. Values carry the information that is combined. A feed-forward network transforms the representation of each position. After repeating this sequence through many layers, an output projection gives the next-token **logits**, one raw score for each vocabulary entry. [Meta architecture][meta-paper]

During next-token training, the target is the token that actually follows a position in the training sequence. A loss measures how much probability the model put on that target. Backpropagation computes gradients, or rates of change of the loss with respect to the model’s numbers. An optimizer uses them to update the checkpoint. Dense transformations run for every token. The embedding lookup can access one row for a given input token, and an individual scalar can have a zero gradient. Keep that distinction when reading descriptions of every parameter being used or updated. [DataCamp][datacamp], [Meta implementation][meta-impl]

### Reconstruct the 8B label

A weight matrix that maps four input channels to three output channels has `4 × 3 = 12` weights. Add the entries in each unique matrix. The **hidden width** is the size of the vector flowing through the decoder. A **head** is one group of attention channels. Llama 3 8B uses grouped-query attention, with 32 query heads sharing eight key/value heads. A head has 128 channels, so the query projection has width 4,096 and each key or value projection has width 1,024. The feed-forward block uses three matrices, expanding to 14,336 channels and projecting back. The input and output token matrices are **untied**, meaning they store independent weights. [Meta architecture][meta-paper], [Meta model SKU source][meta-sku], [Meta implementation][meta-impl]

| Matrices | Calculation | Count |
|---|---|---:|
| Q and output per layer, K and V per layer | `2 × 4,096 × 4,096 + 2 × 4,096 × 1,024` | 41,943,040 |
| Feed-forward per layer | `3 × 4,096 × 14,336` | 176,160,768 |
| Embedding and output projection | `2 × 128,256 × 4,096` | 1,050,673,152 |
| Matrix total | `32 × (41,943,040 + 176,160,768) + 1,050,673,152` | 8,029,995,008 |

The lab counts matrices. The original implementation also has two learned normalization vectors per layer and one after the final layer. Adding `(2 × 32 + 1) × 4,096 = 266,240` yields 8,030,261,248. The nickname rounds either total to 8B. If a model ties its input and output weights, count that shared matrix once. The lab checks the amount the count falls when you set `tiedEmbeddings` to `true`. [Meta implementation][meta-impl]

### Apply the same count to 70B

Llama 3 70B has 80 layers, a hidden width of 8,192, and a feed-forward width of 28,672. It has 64 query heads and still has eight KV heads of width 128. A larger hidden width increases the weight count in both attention and the feed-forward block. The KV width stays at 1,024, which matters when you calculate the cache. [Meta architecture][meta-paper], [Meta implementation][meta-impl]

| Matrices | Calculation | Count |
|---|---|---:|
| Q and output per layer, K and V per layer | `2 × 8,192 × 8,192 + 2 × 8,192 × 1,024` | 150,994,944 |
| Feed-forward per layer | `3 × 8,192 × 28,672` | 704,643,072 |
| Embedding and output projection | `2 × 128,256 × 8,192` | 2,101,346,304 |
| Matrix total | `80 × (150,994,944 + 704,643,072) + 2,101,346,304` | 70,552,387,584 |

The matrix totals differ by about 8.79×. The per-token KV-cache sizes differ by 2.5× because both models cache the same number and size of KV heads, and 70B has `80 / 32 = 2.5` times as many layers. The memory examples use the rounded model labels so the arithmetic is easy to reproduce.

### Read a mixture-of-experts label

In a **dense** model the feed-forward blocks use the same weight matrices for each token. A **mixture of experts**, or MoE, contains multiple alternative feed-forward networks in some or all layers. A **router** scores the experts and sends each token to a selected subset. The selected experts’ outputs are combined using routing weights, while shared components such as attention still run. Different tokens can activate different experts, including within a single batch. [Qwen3 technical report][qwen-paper], [vLLM expert parallelism][experts]

Imagine a simplified layer with 2 million shared parameters and eight experts of 1 million each. Its total is `2 + 8 × 1 = 10` million. Selecting two experts per token makes the active count `2 + 2 × 1 = 4` million. A batch spread across routes can touch every expert despite each token using two. Qwen reports 30.5B total and 3.3B activated for Qwen3-30B-A3B. That is about 10.8% of its parameters. The model card separately reports eight active experts out of 128. The latter fraction counts experts equally and excludes shared weights from the calculation. Naming conventions differ by publisher, so use the accompanying model card for other labels. [Qwen model card][qwen]

All experts remain part of the stored model. An engine can keep them resident on one device, split them across devices, or move weights between memory tiers. The active count indicates sparse work per token and cannot predict tokens per second on its own. Weight movement, routing and inter-device communication, hardware, kernels, batching, and input length affect speed. For an actual comparison, measure **time to first token** from request arrival through prompt processing to the first output token, time per subsequent generated token, and throughput at the same concurrency. Record input and output lengths, quantization, engine, and hardware. [vLLM expert parallelism][experts], [vLLM metrics][metrics], [Hugging Face offloading][offload]

## Estimate inference memory

Start with two separate calculations. Estimate the stored weight payload, then budget the additional memory used at runtime. These examples describe inference. Training may require gradients, optimizer state, and retained activations with a different memory profile.

### Weights, units, and quantization

Multiply total parameters by `bits per stored weight / 8` to estimate weight bytes. Divide by `10^9` for decimal GB or `2^30` for binary GiB. Here `70B` denotes 70 billion exactly for planning arithmetic. At 16 bits, `70 × 10^9 × 2 = 140 × 10^9` bytes, about 130.39 GiB. At ideal 4-bit packing it is `35 × 10^9` bytes, about 32.60 GiB. For Qwen’s 30.5B MoE at 16 bits, budget 61 GB of ideal weight payload using the total. Using 3.3B would produce an estimate of 6.6 GB, insufficient to hold the checkpoint. [DataCamp][datacamp], [Qwen model card][qwen]

| Weight representation | Ideal bytes per weight | 8B (GB) | 70B (GB) | 30.5B (GB) |
|---|---:|---:|---:|---:|
| FP32 | 4 | 32 | 280 | 122 |
| FP16 or BF16 | 2 | 16 | 140 | 61 |
| 8-bit | 1 | 8 | 70 | 30.5 |
| 4-bit | 0.5 | 4 | 35 | 15.25 |

**Quantization** approximates weights with lower-bit representations. Blocks may store scales or other information needed to reconstruct values, and some tensors may retain higher precision. A Q4_K-encoded tensor, for example, uses about 4.5 bits per weight including block overhead. If every weight in a hypothetical 70B checkpoint used that representation, the payload would be 39.375 GB before other allocations. Check the actual artifact size and engine support. A lower-bit format can trade off quality, speed, and compatibility, so compare on your task rather than inferring the effect from the bit count. [llama.cpp tensor encodings][quant]

### Cache and runtime working memory

During prompt processing and generation, the **key/value cache**, or KV cache, stores previously computed keys and values for eligible positions. Reusing them avoids recomputing those projections for the previous tokens at each new generation step. For a uniform full-attention decoder, a one-token footprint is `2 × layer count × KV heads × head dimension × bytes per cache element`. The factor of two represents keys plus values. Count KV heads, since grouped-query attention reuses their contents for multiple query heads. For multiple sequences, multiply by the total number of cached positions, adjusting for actual reservation, sharing, or padding. [Transformers cache shapes][cache-shapes], [Transformers cache implementations][cache], [Meta architecture][meta-paper]

| Shape, 16-bit KV | Arithmetic per token | 8,192 positions | 131,072 positions |
|---|---|---:|---:|
| Llama 8B, 32 layers and eight KV heads of dimension 128 | `2 × 32 × 8 × 128 × 2 = 131,072 bytes` | 1 GiB | 16 GiB |
| Llama 70B, 80 layers and eight KV heads of dimension 128 | `2 × 80 × 8 × 128 × 2 = 327,680 bytes` | 2.5 GiB | 40 GiB |

The original Llama 3 8B release has an 8K context limit. Llama 3.1 supports 128K for its 8B and 70B releases. Read the 128K column as arithmetic for those corresponding Llama 3.1 shapes. Four 8B sequences at 8,192 cached positions each sum to 4 GiB before sharing or allocation effects. A static cache can allocate for a configured capacity. Sliding windows and quantized caches can change the footprint. Weight quantization and cache quantization are separate decisions. [Llama 3 model card][llama3], [Llama 3.1 model card][llama31], [Transformers cache implementations][cache]

DataCamp offers a 20% extra allowance as a rule of thumb. Put actual components into the estimate when you have a target workload. An ideal 8B 16-bit payload takes 16 GB and its full 128K cache takes another 16 GiB, about 17.18 GB. That totals roughly 33.18 GB before temporary workspaces, runtime buffers, and other memory users. Check what is reserved per device, available memory after other processes, and whether the runtime can place the weights and cache where needed. Measure peak allocation at realistic input length and concurrency before relying on a fit estimate. [DataCamp][datacamp], [Transformers cache implementations][cache], [Hugging Face offloading][offload]

## Choose the next token

At one decoding step, the model outputs a vector of logits. **Softmax** exponentiates the scores and normalizes them so the probabilities sum to one. **Temperature** `T` rescales differences between logits before softmax. With logits `z` and maximum logit `m`, use `exp((z[i] − m) / T)` and divide each result by the sum. Subtracting the common maximum leaves the mathematical probabilities unchanged and prevents exponential overflow. For positive `T`, the ranking stays the same. Lower `T` concentrates mass on high scores, and higher `T` spreads it. [Transformers generation][generation]

Use four hypothetical single-token labels from a scheduling workflow, in order `review`, `retake`, `defer`, `escalate`. The fixed logits are `[3, 2, 1, 0]`. At `T = 1` the shifted logits are `[0, −1, −2, −3]`. The exponentials sum to about `1 + 0.367879 + 0.135335 + 0.049787 = 1.553001`. The first probability is `1 / 1.553001 ≈ 0.643914`. At `T = 0.5`, the first two shifted logits are `0` and `−2`, so the second exponent is already much smaller than the first. These scores are original fixtures with no model or tokenizer behind the labels.

| Temperature | review | retake | defer | escalate |
|---|---:|---:|---:|---:|
| 0.5 | 86.50% | 11.71% | 1.58% | 0.21% |
| 1 | 64.39% | 23.69% | 8.71% | 3.21% |
| 2 | 45.51% | 27.60% | 16.74% | 10.15% |

**Top-p**, also called nucleus sampling, takes the smallest descending prefix whose probability sums to at least `p`. The token that crosses the threshold is included. At `T = 1` and `p = 0.85`, `review` alone contributes about `0.643914`. Adding `retake` gives `0.880797`, so the prefix stops there. Renormalizing yields `review ≈ 0.7311` and `retake ≈ 0.2689`. Think of those as two adjacent intervals on `[0, 1)`. A draw of `0.75` falls in the second interval. The demo fixes that draw deliberately so you can check it by hand. The code applies temperature first, sorts ties in original input order, and rounds only for display. [Nucleus sampling paper][nucleus-paper], [Transformers generation][generation]

Top-k sampling instead keeps a fixed number of candidate tokens. Top-p adapts the count to the distribution. At `T = 0.5` and `p = 0.85` the first token alone clears the threshold. When `T = 2` at the same `p`, three tokens survive. [Transformers generation][generation]

Greedy decoding picks the largest next-token score at each step. It is useful to think of it as a separate rule from the formula that divides by temperature. The lab rejects zero explicitly. Hosted APIs may implement zero through a special case, omit the control, or restrict it for a model or reasoning mode. A backend can vary across releases, hardware, and numerical execution even when you hold model inputs and settings constant. Use structured output constraints and validation for data extraction where available. Low temperature can favor a wrong high-scoring continuation as easily as a correct one. [Transformers generation][generation], [OpenAI Responses API][responses], [OpenAI deployment checklist][deployment], [PyTorch reproducibility][repro]

To compare sampling settings, begin with a fixed prompt and try varying temperature while leaving top-p alone. Then choose one temperature and vary the cutoff. A change in the first emitted token can affect every subsequent step because the model conditions on its earlier output. [Transformers generation][generation]

## Set up the local lab

| Component | Version or requirement |
|---|---|
| Reference OS and shell | Windows x64 10.0.26300, PowerShell 7.6.9 |
| Node.js and npm | 24.21.0 and 12.2.3 |
| Compiler | TypeScript 5.9.3, pinned in the root manifest and lockfile |
| Runtime package dependencies | None for the lab |
| Model weights or API credentials | None |

Use these PowerShell commands from the study folder. `npm ci` installs the exact compiler in the lockfile and may need the public registry. After installation the build and execution use only local files. On Windows, using `npm.cmd` selects the command shim directly. Package-manager commands below are for readers running the project locally. The execution evidence records how they were invoked in this workspace. [Node.js releases][node-releases], [npm ci][npm-ci]

```powershell
node --version
npm.cmd --version
npm.cmd ci --ignore-scripts --no-audit --no-fund
npm.cmd run typecheck
npm.cmd run build
npm.cmd start
npm.cmd test
```

The manifest names the commands. The configuration tells TypeScript to enforce strict types and emit JavaScript under `dist/`. The `NodeNext` setting mirrors Node’s module resolution. Source imports end in `.js` because they point at the files Node will load after compilation. An `interface` describes the properties an object must have during checking. It disappears from the emitted JavaScript. If you are recreating the lab in an empty folder, use the standalone configuration and existing npm-generated lockfile below. The three TypeScript files belong in `parameters/`. [TypeScript strict mode][ts-strict], [TypeScript module reference][ts-modules]

`package.json`

```json
{
  "name": "llm-parameters-study",
  "version": "1.0.0",
  "private": true,
  "type": "module",
  "packageManager": "npm@12.2.3",
  "engines": { "node": "24.21.0" },
  "scripts": {
    "typecheck": "tsc --noEmit",
    "build": "tsc",
    "start": "node dist/parameters/demo.js",
    "test": "node dist/parameters/checks.js"
  },
  "devDependencies": { "typescript": "5.9.3" }
}
```

`tsconfig.json`

```json
{
  "compilerOptions": {
    "target": "ES2022",
    "module": "NodeNext",
    "strict": true,
    "rootDir": ".",
    "outDir": "dist",
    "noEmitOnError": true,
    "types": []
  },
  "include": ["parameters/**/*.ts"]
}
```

`package-lock.json` (generated by npm)

```json
{
  "name": "llm-parameters-study",
  "version": "1.0.0",
  "lockfileVersion": 3,
  "requires": true,
  "packages": {
    "": {
      "name": "llm-parameters-study",
      "version": "1.0.0",
      "devDependencies": {
        "typescript": "5.9.3"
      },
      "engines": {
        "node": "24.21.0"
      }
    },
    "node_modules/typescript": {
      "version": "5.9.3",
      "resolved": "https://registry.npmjs.org/typescript/-/typescript-5.9.3.tgz",
      "integrity": "sha512-jl1vZzPDinLr9eUt3J/t7V6FgNEw9QjvBPdysz9KfQDD41fQrC2Y4vKQdiaUpFT4bXlb1RHhLpp8wtm6M5TgSw==",
      "dev": true,
      "license": "Apache-2.0",
      "bin": {
        "tsc": "bin/tsc",
        "tsserver": "bin/tsserver"
      },
      "engines": {
        "node": ">=14.17"
      }
    }
  }
}
```

`.gitignore`

```gitignore
node_modules/
dist/
```

## Run the parameters and sampling lab

`parameters/parameters.ts` contains the reusable arithmetic and sampling operations. `decoderCount` accepts a decoder shape and totals the matrices. `idealWeightBytes` and `kvBytesPerToken` perform separate calculations so cache size stays visible. `temperatureDistribution` converts scores to probabilities. `nucleus` accepts that normalized output and recalculates the retained probabilities. `drawToken` maps a fixed draw to an interval. The sampling helpers assume their input comes from the previous probability calculation. Treat `decoderCount` as a formula for the Llama-style matrix layout described above. Other architectures can have different projections, sharing, and normalization.

```typescript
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
```

`parameters/demo.ts` prints the 8B and 70B matrix counts side by side and uses both shapes for their KV-cache estimates. The `as const` expression preserves the tuple’s element types for the two model-size rows. `toFixed` makes the display readable while leaving the calculations on unrounded numbers.

```typescript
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
```

`parameters/checks.ts` checks both exact matrix counts, unit math, numerical stability, nucleus membership, renormalization, and draw boundaries. Its exception check verifies that passing zero temperature produces a clear JavaScript error before computing the distribution. The executable returns a failure exit status if an assertion throws.

```typescript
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
```

**Expected.** The first two lines should show matrix-weight counts of 8,029,995,008 for Llama 3 8B and 70,552,387,584 for Llama 3 70B. The ideal 4-bit estimate for 70B should show 35.00 GB using the rounded model label. At `T = 1` and `p = 0.85`, two tokens should remain and the draw of `0.75` should select `retake`.

**Observed stdout from `node dist/parameters/demo.js`.**

```text
8B reconstruction (matrices): 8029995008
70B reconstruction (matrices): 70552387584
8B ideal weights, 16/8/4 bit (GB): 16.00 / 8.00 / 4.00
70B ideal weights, 16/8/4 bit (GB): 140.00 / 70.00 / 35.00
30.5B ideal weights, 16/8/4 bit (GB): 61.00 / 30.50 / 15.25
8B KV at 8192 / 131072 tokens (GiB): 1 / 16
70B KV at 8192 / 131072 tokens (GiB): 2.5 / 40
T=0.5: review 86.50% | retake 11.71% | defer 1.58% | escalate 0.21%
T=1: review 64.39% | retake 23.69% | defer 8.71% | escalate 3.21%
T=2: review 45.51% | retake 27.60% | defer 16.74% | escalate 10.15%
T=1, p=0.85: review 73.11% | retake 26.89%
Draw 0.75: retake
```

The resulting table shows how much the *toy distribution* sharpens. To measure a real model, hold the checkpoint, prompt, tokenizer, and other request settings fixed, and collect repeated outputs at each setting you compare. Score task correctness separately from output variety. For extraction, check parse success and exact field accuracy. For multiple valid phrasings, record variety or human judgments as a separate measure. Also track prompt and generated lengths. The scripted checks use known inputs and give no evidence about model quality or latency.

## Troubleshoot the calculations

Setting `T = 0` in the lab triggers a `RangeError` because softmax divides the shifted logits by `T`. The existing check deliberately passes zero and asserts that the error is raised. Restore a positive value such as `0.5` to sample from a sharper distribution. If you intend to choose the highest-scoring token every time for a fixed set of logits, use an explicit greedy rule. The positive-temperature demo remains deterministic because it fixes the draw.

| Symptom | What to inspect |
|---|---|
| A model fails to fit despite the weight estimate | Compare units, look at the actual quantized format, and budget cache and runtime buffers. |
| The same top-p cutoff retains different numbers of tokens | Compare the cumulative mass after temperature scaling. The cutoff is a probability total. |
| The demo or tests cannot find files in `dist/` | From the folder containing `package.json`, run `npm.cmd run build` before `npm.cmd start` or `npm.cmd test`. |

## Exercises

### Exercise 1 — Size a two-request workload

Use the rounded 70B model in the tables, ideal 4-bit weights, 16-bit KV, and two independent 8,192-token requests. Assume one device has 40 GiB available. Compute the weight-plus-cache payload in GiB and estimate how much capacity remains before runtime buffers. Explain which parameter count you would use if the label were 30B-A3B. The skill to check is keeping weight representation, cache representation, and architecture counts distinct. *Hint* — turn 35 decimal GB into GiB before adding the cache entries.

<details>
<summary>Answer and explanation</summary>

The weight payload is `35 × 10^9 / 2^30 ≈ 32.60 GiB`. The full-attention cache sums to `2 × 2.5 = 5 GiB`, so the subtotal is about 37.60 GiB and idealized headroom is 2.40 GiB. A real quantized file and runtime can consume that headroom. For 30B-A3B use the model card’s 30.5B total for the weight payload. Calculate its cache separately from its layers, KV heads, head dimension, and runtime cache format.

</details>

### Exercise 2 — Change the nucleus cutoff

In `parameters/demo.ts`, keep the input logits `[3, 2, 1, 0]`, temperature `1`, and draw `0.75`. Change `0.85` to `0.95` in the call to `nucleus` and update the printed label. Predict the retained tokens and draw result. Rebuild with `npm.cmd run build`, then run `npm.cmd start` to check. The skill to check is using cumulative mass before renormalization and drawing after it. *Hint* — the first two tokens total about 0.881 before truncation.

<details>
<summary>Answer and explanation</summary>

Updated lines in `parameters/demo.ts`.

```typescript
const retained = nucleus(temperatureDistribution(tokens, logits, 1), 0.95);
console.log(`T=1, p=0.95: ${display(retained)}`);
```

`review`, `retake`, and `defer` reach about 0.968 before truncation. They renormalize to about 66.52%, 24.47%, and 9.00%. The draw still lands in `retake`, whose interval now begins near 0.665 and ends near 0.910. To see a changed outcome while holding a draw fixed across runs, try `0.70` at both thresholds. At `p = 0.85` it picks `review`. At `p = 0.95` it picks `retake`.

</details>

## Execution evidence

The rerun used a copy of the supplied source and package files in the Windows environment listed above. The standalone configuration shown in this guide was also checked with the same pinned compiler. The evidence labels distinguish the article’s report from checks run for this guide.

| Claim or step | Evidence label | Source | What was executed | Observed result | Limitation |
|---|---|---|---|---|---|
| Author’s 30B-class MoE ran faster than an 8B model on his system | Author reported | [DataCamp][datacamp] | — | Article reports an RTX 3090 Ti observation | No timings or controlled benchmarking reproduced here |
| Generate root lockfile and install pinned compiler | I ran this | Root manifests and [npm ci][npm-ci] | `rtk proxy npm.cmd install --package-lock-only --ignore-scripts --no-audit --no-fund --fetch-retries=0` and `rtk proxy npm.cmd ci --ignore-scripts --no-audit --no-fund --fetch-retries=0` | The lockfile was created and one package installed | Public registry needed for this installation |
| Type-check and build the TypeScript lab | I ran this | TypeScript project files | `rtk proxy npm.cmd run typecheck` and `rtk proxy npm.cmd run build` | Both exited successfully | Checks compilation and static types |
| Model-count, memory, sampling, and invalid-temperature cases | I ran this | `parameters/` | `rtk proxy npm.cmd start` and `rtk proxy npm.cmd test` | Demo stdout shown above and all 14 checks passed | Calculates numbers and samples fixed scores locally |
| Repeat the demo and compare full stdout | I ran this | `parameters/demo.ts` | Two runs of `node dist/parameters/demo.js` | Identical stdout | Fixed inputs on the tested Windows runtime |
| Real model quality, throughput, and device memory | Not tested | Model cards, [vLLM metrics][metrics], local lab | — | No inference runtime measurements collected | No model checkpoint or inference service used |

## Glossary

| Term | Meaning here |
|---|---|
| Parameter, activation | Learned tensor entry, and an intermediate value computed as the model runs, respectively |
| Total and active parameters | All stored parameters and the subset counted as participating for one token, by the publisher’s accounting |
| Mixture of experts (MoE), router | A layer with multiple expert networks, and the component that selects which experts process each token |
| Logit, softmax | Unnormalized score, and exponential normalization that turns scores into probabilities |
| Temperature, top-p | Score scaling before softmax, and smallest descending probability prefix reaching a mass threshold |
| Token, context window | Tokenizer unit, and the sequence length the model or runtime supports |
| Quantization, KV cache | Lower-bit numerical representation, and stored attention keys and values for prior positions |

## References and license notes

The TypeScript lab and mock token outcomes were written for this guide. The article, architecture papers, model cards, and official documentation informed the explanations and calculations.

- Source article and independent comparison. [DataCamp public edition][datacamp], [DataCamp app edition][datacamp-app]
- Architecture and training references. [Meta Llama 3 paper][meta-paper], [Meta implementation][meta-impl], [Meta SKU list][meta-sku], [Qwen3 model card][qwen], [Qwen3 paper][qwen-paper], [Chinchilla paper][chinchilla]
- Model and format licenses checked. Meta Llama 3 and 3.1 each use their respective Llama community license with model-specific terms. Qwen3-30B-A3B is Apache-2.0. The llama.cpp repository for the cited encoding documentation is MIT. [Llama 3 license][llama3-license], [Llama 3.1 license][llama31-license], [Qwen3 license][qwen-license], [llama.cpp license][quant-license]
- Local tooling licenses checked. TypeScript is Apache-2.0, Node.js uses MIT with notices for bundled components, and npm CLI is Artistic-2.0. These packages are installed separately from project source. [TypeScript 5.9.3 license][ts-license], [Node.js license][node-license], [npm CLI license][npm-license]

[datacamp]: https://www.datacamp.com/tutorial/llm-parameters-explained
[datacamp-app]: https://app.datacamp.com/learn/tutorials/llm-parameters-explained
[meta-paper]: https://arxiv.org/html/2407.21783#S3.T3
[meta-impl]: https://github.com/meta-llama/llama3/blob/main/llama/model.py
[meta-sku]: https://github.com/meta-llama/llama-models/blob/main/models/sku_list.py
[llama3]: https://huggingface.co/meta-llama/Meta-Llama-3-8B
[llama31]: https://huggingface.co/meta-llama/Llama-3.1-8B
[llama3-license]: https://github.com/meta-llama/llama3/blob/main/LICENSE
[llama31-license]: https://github.com/meta-llama/llama-models/blob/main/models/llama3_1/LICENSE
[qwen]: https://huggingface.co/Qwen/Qwen3-30B-A3B
[qwen-paper]: https://arxiv.org/html/2505.09388
[qwen-license]: https://huggingface.co/Qwen/Qwen3-30B-A3B/blob/main/LICENSE
[chinchilla]: https://arxiv.org/html/2203.15556#S4
[quant]: https://github.com/ggml-org/llama.cpp/wiki/Tensor-Encoding-Schemes
[quant-license]: https://github.com/ggml-org/llama.cpp/blob/master/LICENSE
[cache]: https://huggingface.co/docs/transformers/en/kv_cache
[cache-shapes]: https://huggingface.co/docs/transformers/en/cache_explanation#cache-storage-implementation
[offload]: https://huggingface.co/docs/accelerate/en/concept_guides/big_model_inference
[experts]: https://docs.vllm.ai/en/latest/serving/expert_parallel_deployment/
[metrics]: https://docs.vllm.ai/en/latest/usage/metrics/
[nucleus-paper]: https://arxiv.org/abs/1904.09751
[generation]: https://huggingface.co/docs/transformers/en/main_classes/text_generation
[responses]: https://developers.openai.com/api/reference/resources/responses/methods/create
[deployment]: https://developers.openai.com/api/docs/guides/deployment-checklist
[repro]: https://docs.pytorch.org/docs/stable/notes/randomness.html
[node-releases]: https://nodejs.org/en/about/previous-releases
[node-license]: https://github.com/nodejs/node/blob/main/LICENSE
[npm-ci]: https://docs.npmjs.com/cli/commands/npm-ci/
[npm-license]: https://github.com/npm/cli/blob/latest/LICENSE
[ts-strict]: https://www.typescriptlang.org/tsconfig/strict.html
[ts-modules]: https://www.typescriptlang.org/docs/handbook/modules/reference.html#node16-node18-node20-nodenext
[ts-license]: https://github.com/microsoft/TypeScript/blob/v5.9.3/LICENSE.txt
