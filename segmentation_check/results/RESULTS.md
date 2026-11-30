# Segmentation check: results

We checked how DictaBERT-joint (base and tiny) splits Hebrew prefixes on 140 words from our customer-service cases (100 random words + 40 trap words); 2 rows could not be matched, so 138 rows were scored. Base got 97.8% right with 1 harmful error(s); tiny got 97.8% with 1 harmful error(s), and runs at 142.8 ms per sentence vs. 320.2 ms for base on CPU.


# Error types
- **Harmful:** the model splits off a letter that belongs to the word itself. If the compressor then drops that "prefix", the word breaks or changes meaning. Example: ומיד → ומ + יד, so dropping ומ leaves יד ("hand") instead of מיד ("immediately").
- **Harmless:** the model misses a real prefix and leaves the word whole. Nothing breaks; the compressor just loses one chance to trim. Example: לזה left unsplit instead of ל + זה.
- **N/A:** the word couldn't be matched in the model output (prefix attached to a symbol, e.g. לד״ר, מ-72). Not scored.

| Metric | base | tiny |
|---|---|---|
| Scored rows (N/A excluded) | 138 | 138 |
| Correct | 135 | 135 |
| Accuracy | 97.8% | 97.8% |
| Harmful errors | 1 | 1 |
| Harmless errors | 2 | 2 |
| Accuracy, trap rows (40) | 100.0% | 100.0% |
| Accuracy, sample rows (98) | 96.9% | 96.9% |
| ms per sentence (CPU) | 320.2 | 142.8 |
| Parameters | 186.0M | 45.2M |

![Base vs. tiny: errors and speed](model_comparison.png)

## Does it pass?

> **Pass:** ≥ 90% correct and ≤ 2 harmful errors → use as is.
> **Fix:** 3–7 harmful errors → add those words to a never-split list + "unsure → keep whole word".
> **Rethink:** > 7 harmful errors or < 80% correct → fine-tune or try another segmenter.

- **base:** 97.8% correct, 1 harmful → **Pass**
- **tiny:** 97.8% correct, 1 harmful → **Pass**

The 2 N/A rows (matching failed) are left out of all numbers.

## Which model?

> **Tiny vs. base:** prefer tiny if it's within 3 points of base and has no extra harmful errors.

- Accuracy gap: +0.0 points (base − tiny)
- Harmful errors: base 1, tiny 1
- Speed: base 320.2 ms/sentence (186.0M params), tiny 142.8 ms/sentence (45.2M params), 2.2× faster

**Outcome: tiny.**

## Errors

| Excel row | Word | Wrong in | Base split | Tiny split | Correct split | Note |
|---|---|---|---|---|---|---|
| 3 | לזה | base | לזה | ל + זה | ל + זה  | harmless - missed prefix |
| 21 | מסלסלה | tiny | מ + סלסלה | מסלסלה | מ + סלסלה | harmless - missed prefix (מ + סלסלה) |
| 84 | בשם | base + tiny | בשם | בשם | ב + שם | harmless - missed prefix; fixed expression, never delete |
| 94 | ומיד | base + tiny | ומ + יד | ומ + יד | ו + מיד | harmful - cut מ off מיד |

## Ideas to improve

1. Fix the 2 N/A rows: a prefix joined to a number or abbreviation with "-" or "״" (מ-72, לד״ר) isn't matched as one word. Handle these in the matching step.
2. Add a small never-split / never-delete list for fixed words the model gets wrong (מיד, בשם).
3. Split stacked prefix blocks into single letters ourselves (וה → ו + ה).
4. Fine-tuning is not worth it now: 1 harmful error in 138 rows is within noise, and fine-tuning would need hundreds of hand-labeled sentences.

## Caveats

- 138 scored rows, so accuracy is only good to about ±3–4 points.
- The data is synthetic customer-service text.
- Labels come mostly from one annotator.

## Our conclusion

TODO: write our conclusion.
