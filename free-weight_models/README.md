# Open-Weight Teacher Compression (`free-weight_models`)

This folder tests **free, open-weight LLMs** (like Qwen and Gemma) as Hebrew prompt compressors.

**The goal:** Find an open-weight "teacher" model (whose license allows distillation) that can shorten Hebrew customer-service prompts to **70%** and **50%** of their length **by deleting words and Hebrew prefixes only**—without rewriting text or losing critical facts. Once we find a strong teacher, we will run it on all 48 cases, evaluate answer accuracy with the Chatbot + Judge, and later use its outputs to train a fast, small **DictaBERT** student model.

---

## The Workflow (How Compression Works)

Every run takes the exact same Hebrew cases, prompts, and rules from `feasibility_test/` (Test 3) so results are 100% comparable to our earlier GPT and Claude tests:

```text
  Hebrew Case              Test 3 Prompt            Open-Weight LLM          Cleaner & Validator           Saved Outputs
(history + doc)   ──►   (70% or 50% target)   ──►  (Ollama / AI Studio) ──► (is_valid_deletion +   ──►  results.jsonl
                                                         ▲                   up to 3 retries)           samples.md
                                                         │                                              summary.csv
                                                Disk Cache (outputs/cache/)
```

1. **Read the data & prompt (no duplication):** Loads Hebrew cases (`history + doc`, leaving questions untouched) from `feasibility_test/data/03/cases_he.json` and reads the exact teacher prompt from `feasibility_test/notebooks/03_spec.md`.
2. **Check the cache:** Before calling any model, checks `outputs/cache/`. If the exact same call was already run, it reuses the saved answer instantly (safe to pause and resume anytime).
3. **Call the LLM & clean the reply:** Sends the prompt through a LangChain pipeline (`prompt | model | cleaner`). The cleaner strips `<think>` tags, code fences, and fixes ASCII quotes inside Hebrew acronyms (`ש"ח` → `ש״ח`) without changing any words.
4. **Validate & retry (up to 3 attempts):** Checks every output with `is_valid_deletion()` from `feasibility_test/`.
   - If the model rewrote, reordered, or invented even one word → rejected and retried.
   - If the output is valid, but still more than **+10%** longer than the target → retried with a feedback message asking it to delete more.
   - Keeps the closest valid answer. If all 3 attempts fail validation, falls back to the original text and marks it as failed.
5. **Score & save reports:** Counts token savings using `o200k_base` (`tiktoken`), checks how many `critical_facts` survived, prints a summary table, and saves everything under `free-weight_models/outputs/runs/<experiment_name>/`:
   - `samples.md` — Easy-to-read Hebrew outputs (best file for manual inspection).
   - `summary.csv` — Average savings, keep rate, facts kept, and failures per model/rate.
   - `results.jsonl` — Full machine-readable data for the upcoming Chatbot + Judge stage.

---

## How It's Built in the Code

Everything is driven by JSON config files in `configs/`, so you can swap models, providers, keep rates, or case limits without touching Python code.

| Path                     | What it does                                                                                                                                               |
| :----------------------- | :--------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `run.py`                 | Main entry point. Loads `.env`, reads the config, runs the pipeline, and writes reports.                                                                   |
| `configs/`               | Experiment settings (`experiment.json` for local Ollama, `smoke_gemma4.json` for Google AI Studio).                                                        |
| `src/config.py`          | Validates the JSON config with Pydantic so typos fail fast before any model runs.                                                                          |
| `src/llm/prompts.py`     | Reads the Test 3 Hebrew prompts straight from `03_spec.md` into a LangChain template.                                                                      |
| `src/llm/models.py`      | Model factory: switches cleanly between `ollama` (local GPU), `google` (AI Studio), and `openai_compatible` APIs.                                          |
| `src/llm/chain.py`       | Runs the LangChain chain, cleans model outputs, and automatically waits/retries on `503`/`429` server busy errors.                                         |
| `src/pipeline/data.py`   | Loads `cases_he.json` and joins `history` + `doc`.                                                                                                         |
| `src/pipeline/cache.py`  | Saves every raw LLM call to `outputs/cache/` by a deterministic hash key.                                                                                  |
| `src/pipeline/runner.py` | Runs the 3-attempt Test 3 retry loop and enforces `is_valid_deletion()`.                                                                                   |
| `src/evaluation/`        | Measures `o200k_base` token savings + `critical_facts` survival (`metrics.py`) and writes `results.jsonl`, `samples.md`, and `summary.csv` (`reports.py`). |
| `outputs/`               | Gitignored folder holding `cache/` and `runs/`.                                                                                                            |

---

## What We Tested So Far (3-Case Smoke Tests: `ins_01`–`ins_03`)

1. **`qwen3:8b` (Local RTX 4060 via Ollama)**
   - **Result:** Failed **5 out of 6** calls.
   - **Takeaway:** Too small for strict Hebrew deletion on long prompts—it paraphrased words, reordered text, corrupted a Hebrew word, and swapped `ש״ח` for `ש"ח`. This test led us to add the Hebrew quote cleaner in `chain.py`.

2. **`gemma-4-31b-it` (Google AI Studio Free Tier)**
   - **Result:** Blocked by temporary `503 UNAVAILABLE` server congestion on Google's side. Saved to retry later.

3. **`gemma-4-26b-a4b-it` (`reasoning: false`, Google AI Studio Free Tier)**
   - **Result:** Passed **6 out of 6** deletion checks cleanly, proving the full pipeline (caching, cleaning, backoff retries, scoring) works end-to-end.

   | Target Keep | Token Savings | Actual Keep (Words) | Facts Kept | Failures | Length Misses |
   | :---------: | :-----------: | :-----------------: | :--------: | :------: | :-----------: |
   |   **70%**   |     2.90%     |         97%         |   97.78%   |  0 / 3   |     3 / 3     |
   |   **50%**   |    21.91%     |         78%         |   97.78%   |  0 / 3   |     3 / 3     |
   - **Takeaway:** Zero hallucinations and very clean Hebrew, but **too cautious without thinking enabled**. At 70% it barely deleted anything; at 50% it did well on `ins_02` (35.4% token savings, 100% facts kept) but left most of the policy text untouched on `ins_03`.

---

## Next Tasks & Trials

We will keep running fast 3-case smoke tests until a model hits **0–1 failures**, actual keep rates close to **70% / 50%**, and high **facts kept**:

1. **Trial 1 — Turn thinking ON for `gemma-4-26b-a4b-it`:** Test a new config with `"reasoning": true` and `"max_output_tokens": 8192` to see if planning tokens fix the under-compression.
2. **Trial 2 — Retry `gemma-4-31b-it` (dense 31B):** Test during quieter Google AI Studio hours (much larger active parameter count than 26B-A4B).
3. **Trial 3 — Benchmark a second model family (Colab GPU or hosted API):** Run **`Qwen3-32B`** or **`Llama 3.3 70B`** (e.g., on Google Colab L4/A100 with zero `503` errors) to compare against Gemma.
4. **Scale & Evaluate the Winner:** Run the best 1–2 teachers on all **48 Hebrew cases**, connect `results.jsonl` to the Test 3 **Chatbot + Judge** evaluation against our GPT/Claude baseline, and then move to morpheme alignment and **DictaBERT** student training.
