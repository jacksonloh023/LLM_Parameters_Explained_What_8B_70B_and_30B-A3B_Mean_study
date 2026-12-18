# LLM Parameters Study Lab

This independent write-up is intended for personal study and non-commercial use only.

Compare dense 8B and 70B models, interpret total and active parameters in a mixture of experts (MoE), and estimate inference memory. The TypeScript lab shows how temperature and top-p reshape a fixed next-token distribution. Based on Vaibhav Mehra’s [LLM Parameters Explained: What 8B, 70B and 30B-A3B Mean](https://www.datacamp.com/tutorial/llm-parameters-explained).

Open the [study guide](LLM_Parameters_Explained_What_8B_70B_and_30B-A3B_Mean_study.md) for the explanations, complete source listings, calculations, exercises, and [references and license notes](LLM_Parameters_Explained_What_8B_70B_and_30B-A3B_Mean_study.md#references-and-license-notes).

| File or folder | What it contains |
|---|---|
| `parameters/` | Model counting, weight and KV-cache estimates, sampling demo, and 14 checks |
| `package.json`, `package-lock.json`, `tsconfig.json`, `.gitignore` | Root lab configuration and locked compiler |

## PowerShell quick start

Use Node.js 24.21.0 and npm 12.2.3 to match the tested environment. From this folder, install the pinned compiler and run the local lab.

```powershell
npm.cmd ci --ignore-scripts --no-audit --no-fund
npm.cmd run typecheck
npm.cmd run build
npm.cmd start
npm.cmd test
```

Dependency installation may need internet access. The lab runs locally with no credentials. Expect `8029995008` and `70552387584` for the 8B and 70B weight-matrix counts, respectively, `35.00` GB for ideal 4-bit 70B weights, and `retake` for the fixed draw after applying top-p at `0.85`.

The lab compiled, produced identical output on repeat runs, and passed all 14 checks on Windows. The memory figures are estimates and the token scores are fixed examples.
