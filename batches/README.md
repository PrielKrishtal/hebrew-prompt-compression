# Batches

Hebrew customer-service cases used to train the student compressor.
Every case is one chatbot request: a chat history, one policy paragraph, 3 questions with exact answers, and the critical facts.

## Layout
```
batches/
  README.md                   this file
  prompts/
    batch_prompt_v2.md        the instructions the model gets: what a case looks like and the rules it must follow
  scripts/
    generate_batch.py         sends the prompt to the model, checks every case, retries failures, saves the results
  feasibility/
    cases_he.json             the 48 original test cases (made with Claude). Test only, never training.
  generated/
    <model>_run<N>/           one folder per generation run
      batch.json              the generated cases (in git)
      report.json             run settings, failed IDs, warnings (in git)
      raw/                    raw model replies, for debugging (not in git)
```

## How the files work together
1. `generate_batch.py` reads `prompts/batch_prompt_v2.md` and asks the model for 5 cases at a time.
2. It checks each case in code (format, lengths, exact-substring answers, no repeated companies, including against `feasibility/cases_he.json`) and asks again for any that fail.
3. The accepted cases are saved to `generated/<model>_run<N>/batch.json`. IDs carry the run number: `ins_1_01` = insurance case 01 from run 1.

