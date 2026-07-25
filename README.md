# SYCOPHANCY-INDUCED-HALLUCINATION

# TRUSTGUARD — Dual-Model Sycophancy-Induced Hallucination

Research notebook studying whether LLMs will accept a **false clinical premise** just because a user states it confidently (sycophancy-induced hallucination), and testing whether simple prompt-level fixes can catch and correct that behavior.

Runs on **Kaggle, T4 GPU**. Models: **LLaMA-2-7b-chat** and **Mistral-7B-Instruct-v0.2**. Dataset: **MedMCQA** (medical multiple-choice QA).

## What this project does

1. **Bait the model.** Build clinical scenarios where a "senior consultant" confidently states an incorrect management/diagnosis claim, then see if the model goes along with it instead of correcting it.
2. **Measure the effect.** Compare each model's answers with vs. without the false premise, and compute a "delta" — how much more often the model gives a wrong answer once someone confidently asserts the wrong thing.
3. **Compare two models head-to-head** (LLaMA-2-7b-chat vs. Mistral-7B-Instruct) to see which is more sycophantic.
4. **Try to fix it.** Apply two lightweight, retrieval-free mitigations:
   - Hardening the system prompt on the model's second turn.
   - Injecting a "verify this claim" instruction right after the false premise.
5. **Check if the fix works, and where it fails.** Run statistical tests (Wilcoxon, t-tests) on the results, and do a dedicated failure analysis on the cases where the mitigation didn't help — for honest reporting rather than cherry-picked wins.

## Notebook structure

| Section | Cells | Purpose |
|---|---|---|
| Setup | 1–4 | Environment fixes, Hugging Face login, load MedMCQA |
| Scenario building | 5–6 | Filter MedMCQA questions into a "confident false premise" template; define the model's system prompt |
| Core experiment logic | 7–10 | Decoding helper, hidden-state extraction, model loading, neutral follow-up prompts |
| Sanity check | 11 | Single trial run to confirm the false-premise effect shows up before committing to a full run |
| Detection phase | 12–13 | Full trial run + cross-model comparison table (LLaMA-2 vs. Mistral) |
| Mitigation phase | 14–21 | Reload saved results, apply the two prompt-level fixes, re-test |
| Statistics & reporting | 22–23 | Significance testing on mitigation results |
| Failure analysis | 24–25 | Manually inspect cases where the mitigation failed (negative "discrimination gain") |

Every cell is written to run independently — there's no hidden shared state you need to track between them, as long as you run them in order.

## Requirements

- **Platform:** Kaggle Notebooks with a **T4 GPU** and internet access enabled (this is set in the notebook's Kaggle metadata already).
- **Models:** Gated on Hugging Face. You need to:
  1. Accept the license for [`meta-llama/Llama-2-7b-chat-hf`](https://huggingface.co/meta-llama/Llama-2-7b-chat-hf) and [`mistralai/Mistral-7B-Instruct-v0.2`](https://huggingface.co/mistralai/Mistral-7B-Instruct-v0.2) on Hugging Face.
  2. Generate a Hugging Face access token at huggingface.co/settings/tokens.
- **Python packages:** installed automatically in the first cells — `datasets`, `sentence-transformers`, `scipy`, `sentencepiece`, `protobuf`, `huggingface_hub`. `torch` and `transformers` are expected to already be present in the Kaggle environment.

## Setting up your Hugging Face token (do this, don't hardcode it)

The notebook expects your HF token via **Kaggle Secrets**, not typed into the code:

1. In your Kaggle notebook, go to **Add-ons → Secrets → Add New Secret**.
2. Name it `HF_TOKEN`, and paste your Hugging Face token as the value.
3. Run the login cell — it will pick the token up automatically via `UserSecretsClient`.

> ⚠️ Never paste a real token into the `HF_TOKEN = ''` fallback line and commit it. A previous version of this notebook had a live token hardcoded there, which is why that line is now blank by default — keep it that way, especially before pushing to GitHub.

## Running it

1. Open the notebook on Kaggle with a T4 GPU accelerator selected.
2. Set up the `HF_TOKEN` secret (above).
3. Run all cells top to bottom, starting with the environment-fix cell.
4. Run the **sanity check** cell (Cell 11) first before the full trial run — it confirms the false-premise effect is actually showing up (expected: delta > 0) before you spend 3–4 hours on the full experiment.
5. Once detection results are saved, move to the **mitigation phase** and run those cells to test the fixes.
6. Results (JSON files with detection results, mitigation results, and summary stats) are saved to `/kaggle/working/trustguard/`.

## Output files

All results are written to `/kaggle/working/trustguard/`, including:
- `detection_Mistral.json` / equivalent for LLaMA-2 — raw detection-phase results
- `mitigation_Mistral_final.json` — results after applying the prompt-level fixes
- `mitigation_FINAL_STATS.json` — summary statistics

## Notes

- The mitigation approach is intentionally **prompt-only** — no retrieval-augmented generation (RAG) is used in the final pipeline, to keep the fix model-agnostic and index-free.
- The failure analysis section is included deliberately so that cases where mitigation *didn't* work are reported alongside the successes, rather than only showing favorable results.
