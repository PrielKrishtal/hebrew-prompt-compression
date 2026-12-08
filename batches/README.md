# Batches

Hebrew customer-service cases used to train the student compressor.
Every case is one chatbot request: a chat history between a customer and an agent, one policy paragraph (the "doc"), 3 questions with exact answers, and the critical facts.

## Layout
```
batches/
  README.md                   this file
  prompts/
    batch_prompt_v2.md        instructions for the model: what a case looks like and every rule it must follow
    topics.json               (planned) sub-areas per domain + customer goals, assigned to cases by the script
  scripts/
    generate_batch.py         builds the requests, calls the model, checks every case, retries, saves
    view_batch.py             turns a run's batch.json into review.html (readable right-to-left page)
  feasibility/
    cases_he.json             the 48 original test cases (made with Claude). Test only, never training.
  generated/
    <model>_run<N>/           one folder per run
      batch.json              accepted cases (in git)
      report.json             run settings, failed IDs, warnings (in git)
      review.html             reading page made by view_batch.py
      raw/                    raw model replies and thinking (not in git)
```

## What a case looks like
Keys, in this order: `id`, `domain`, `history`, `doc`, `questions`, `correct_answers`, `critical_facts`.
- `history`: 4–8 turns, each line starts with `לקוח: ` or `נציג: `, customer first. The agent introduces themselves and the company, and the last agent turn says they are checking the terms (the answer is never given in the chat).
- `doc`: one formal policy paragraph, 120–250 words, title `נושא – שם המסלול.`, dense with numbers, conditions (בתנאי ש, ובלבד ש, רק אם) and negations (אינו כולל, לא יינתן), plus distractor rules.
- `questions`: Q1 needs a number from the doc, Q2 a condition or negation from the doc, Q3 a detail found only in the chat.
- `correct_answers`: 1–8 words each, exact substrings of the chat or doc.
- `critical_facts`: 8–15 exact substrings (numbers, dates, names, plans, negations) that cover the answers.
- Hebrew abbreviations use gershayim ״ (ש״ח), never an ASCII `"`. All companies, people and plans are fictional.

## Domains and IDs
8 domains × 16 cases = 128 per run.

| Domain | IDs | Domain | IDs |
|---|---|---|---|
| insurance | `ins_01`–`ins_16` | online_shopping | `shop_01`–`shop_16` |
| telecom | `tel_01`–`tel_16` | utilities | `util_01`–`util_16` |
| banking | `bank_01`–`bank_16` | it_support | `it_01`–`it_16` |
| health_fund | `health_01`–`health_16` | travel | `travel_01`–`travel_16` |

The model writes `ins_01`; the saved file gets the run number: `ins_1_01` = insurance case 01 from run 1.

## The 8 styles
The case number decides the style: 01–08 follow the table, 09–16 repeat it. The table is written in `batch_prompt_v2.md` and copied into `generate_batch.py` (`LENGTH_PATTERN`), which uses it to put each case's target lengths into the request and to check the result. If you change it, change both.

| Style | Length | History words | Doc words | Customer | Agent |
|---|---|---|---|---|---|
| 1 | short | 100–120 | 130–160 | polite | precise |
| 2 | medium | 190–220 | 170–210 | angry ("!!", "??") | vague ("זה תלוי") |
| 3 | long | 390–450 | 180–230 | rambling, side stories | repetitive, vague |
| 4 | short | 60–80 | 140–160 | very short messages | short, helpful |
| 5 | medium | 180–200 | 160–190 | impatient ("עכשיו", "מהר") | precise |
| 6 | short | 95–110 | 130–160 | slang with typos | casual |
| 7 | medium | 200–230 | 150–180 | polite but firm | restates the obvious |
| 8 | long | 390–450 | 180–220 | formal documented complaint | precise, gives a reference number |

Why styles: the compressor must handle every kind of chat (lots of filler, almost none, slang), and the 48 test cases use the same 8, so training matches testing.

## How a run works
1. The script reads the prompt and the 48 test cases (`--existing`) and plans the run's 128 slots: ID, domain, style.
2. For each request (default: 1 case) it writes: the case ID, its style, its target lengths (doc target asked 30% longer, see below), a one-line summary of each of the 48 test cases and of the run's earlier cases, so the model doesn't reuse their companies, people or stories.
3. Before sending, it asks the server how many tokens the request is. If the answer would not fit in the server's limit, it stops safely; the run can resume.
4. It sends the request to Gemma (vLLM server on the VM) and saves the raw reply in `raw/`.
5. It checks every case in code: keys, no ASCII quotes, chat format, doc 120–250 words, answers are exact substrings, Q3 only in the chat, facts cover the answers, no repeated doc title or company (within the run and against the 48).
6. Good cases are kept. Bad ones are requested again with the exact errors, up to 3 attempts; the reasons are written to the log.
7. After every request it saves `batch.json` and `report.json`. A stopped run resumes where it ended.

The code checks format, not quality. Read ~10–15 cases of every run on `review.html`: is the Hebrew natural, does the style match, does the agent leak the answer, do Q1/Q2 really need the doc, do amounts add up?

## Settings that matter
| Setting | Value | Why |
|---|---|---|
| Cases per request (`--chunk-size`) | 1 | With 5 per request the model shortens each doc to fit (see experiments) |
| Doc target boost (`--doc-boost`) | 1.3 | Gemma writes docs ~20–30% shorter than asked; asking for more lands inside 120–250 |
| Thinking (`--thinking`) | off | 6× slower and no better (see experiments) |
| Temperature | 0.7 | Variety comes from the topic bank, not randomness; higher temperature breaks more rules |
| Run size | 128 now; 64 planned (8 per domain) | Each request lists the run's earlier cases; past ~100 cases it no longer fits the 12,288-token limit |

## Generation setup (college VM)
- Model: google/gemma-4-31B-it, snapshot 842da3794eaa0b77d5f08bae87a17459d91ff475 (Apache 2.0)
- vLLM 0.34.0 as a system service (`vllm-start` / `vllm-status` / `vllm-stop`): FP8 on load (`--quantization fp8_per_tensor`), `--max-model-len 12288`, `--gpu-memory-utilization 0.83`, `--reasoning-parser gemma4`, text only
- Usable VRAM ~40.5 GiB of 48 (the rest is reserved by the vGPU); KV cache 7.15 GiB = 17,929 tokens
- The generator runs in its own small venv (`~/shared/venv-gen`, only `openai` and `tqdm`), apart from vLLM's
- Generator choice: Gemma only; DictaLM 3.0 24B only if Gemma fails the quality gate

## Experiments (6–7 Dec 2026, same 16 cases, seed 7)
One setting changed per row. Experiment runs (`run91`–`run93`) are not training data.

| Run | Change | Accepted | Time | Min per accepted case |
|---|---|---|---|---|
| Pilot 2 | baseline: 5 per request, no boost | 2/16 | ~38 min | ~19 |
| A1 (`run91`) | + doc boost 1.3 | 7/16 | 38 min | 5.4 |
| A2 (`run92`) | + 1 case per request | 11/16 | 35 min | 3.2 |
| B (`run93`) | + thinking | 10/16 | 3 h 16 min | 19.6 |

- Generation speed: 18 tokens/s with one request at a time.
- Remaining failures in A2 were mostly an ASCII `"` in the Hebrew, a fact not copied exactly, or the chat written on one line, not doc length.
- With 16 cases, small differences (10 vs 11) are noise; 2 → 7 → 11 is not.
- Estimate with the A2 settings, one request at a time: ~3.2 min per accepted case (1K ≈ 2–3 days). Running 2–4 requests in parallel should cut this; to be measured.

## Open items
- Quality read of A2's cases (gate before the 1K stage).
- Topic bank: the script assigns each case a sub-area + goal from `prompts/topics.json` and keeps a ledger across runs, so stories don't repeat (e.g. two water-damage cases in a row).
- Cross-run check: new runs reject doc titles and companies that repeat any earlier run (checked in code, not sent to the model).
- Parallel requests (`--workers N`), after a benchmark of 1–4 at once.
- `--per-domain 8` for runs of 64 (8 per domain = one cycle of the 8 styles).
- Auto-fix `ש"ח` → `ש״ח` instead of rejecting the case (to decide).
- ID clash: the 48 test cases use `ins_01` like the generated ones; the copy in `feasibility/` will be renamed to `ins_0_01` with an `orig_id` field.