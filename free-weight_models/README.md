# Open-Weight Teacher Compression (`free-weight_models`)

## Purpose

This module tests **open-weight LLMs** (such as Qwen and Gemma) as deletion-only Hebrew prompt compressors at **70%** and **50%** keep rates. The goal is to find a free/open-weight teacher—whose license allows distillation—that achieves strong `o200k_base` token savings while keeping critical facts intact, under the **exact same conditions** used for GPT and Claude in `feasibility_test/` (Test 3). Chatbot answering and judge grading will connect to these outputs in the next stage.

---

## Steps Taken to Build This Pipeline

1. **Isolated Workspace on a Clean Branch**
   Created `free-weight_models/` on a new branch from `main` so open-weight experiments stay completely separate from `feasibility_test/` without altering any baseline files.
2. **Audited & Connected `feasibility_test/` as Single Source of Truth**
   Instead of copy-pasting prompts or rules, the pipeline reads directly from the feasibility test:
   - **Cases:** `feasibility_test/data/03/cases_he.json` (48 Hebrew cases, combined as `history + "\n\n" + doc`).
   - **Prompts:** `feasibility_test/notebooks/03_spec.md` (`### Teacher (Hebrew)` and `### Teacher length feedback`), parsed verbatim.
   - **Validator:** Imports `is_valid_deletion()` and `first_violation()` directly from `hebrew_token_tax.compressors` so no model can rewrite, reorder, or add words.
3. **Designed a Config-Driven LangChain (LCEL) Architecture**
   Wrapped the prompt, model, and parser into a standard LangChain chain (`prompt | model | cleaner`) controlled by a single JSON file (`configs/experiment.json`) validated with Pydantic (`src/config.py`). Switching between local GPU models (Ollama) and hosted open-weight APIs (OpenRouter, Google AI Studio, etc.) or changing keep rates requires only editing JSON.
4. **Added Open-Weight Safeguards & Resume-Safe Caching**
   - **Output cleaner (`llm/chain.py`):** Deterministically strips `<think>...</think>` blocks and markdown code fences without touching Hebrew wording.
   - **Exact Test 3 retry loop (`pipeline/runner.py`):** Up to 3 attempts per case (retrying invalid deletions and outputs >10% over target with the length-feedback prompt), keeping the closest valid output.
   - **Per-call disk cache (`pipeline/cache.py`):** Saves each attempt immediately to `outputs/cache/` keyed by model, settings, prompt hash, case, and rate—safe to interrupt and resume.
5. **Wired Up Local GPU Smoke Test & Reporting**
   Configured a 3-case smoke test for `qwen3:8b` on an RTX 4060 via Ollama (`max_concurrency: 1`) and built `evaluation/` to score `o200k_base` token savings and `critical_facts` retention, exporting machine-readable JSONL, a human-readable Hebrew preview (`samples.md`), and a CSV leaderboard.

---

## Structure

| Path                      | Responsibility                                                                                                     |
| :------------------------ | :----------------------------------------------------------------------------------------------------------------- |
| `configs/experiment.json` | Control panel: models, provider settings, keep rates, and `case_limit` (`3` or `null`)                             |
| `src/config.py`           | Strict Pydantic schemas that catch JSON typos before running                                                       |
| `src/llm/`                | `prompts.py` (loads `03_spec.md`), `models.py` (LangChain model factory), `chain.py` (LCEL chain + cleaner)        |
| `src/pipeline/`           | `data.py` (loads `cases_he.json`), `cache.py` (disk cache), `runner.py` (3-attempt retry & validation loop)        |
| `src/evaluation/`         | `metrics.py` (`o200k_base` savings + `critical_facts`), `report.py` (`results.jsonl`, `samples.md`, `summary.csv`) |
| `run.py`                  | Single entry point that ties everything together                                                                   |
| `outputs/`                | Gitignored folder for `cache/` and `runs/<experiment_name>/`                                                       |

---

## How to Use

### 1. Setup (One-Time per Machine)

With the project `.venv` active and [Ollama](https://ollama.com/) running:

```bash
ollama pull qwen3:8b
pip install langchain-core langchain-ollama
```
