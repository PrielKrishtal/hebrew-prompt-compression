<div align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/logo_banner.png" />
    <img src="assets/logo_banner_light.png" alt="Hebrew Prompt Compression" width="440" />
  </picture>

  <p>
    <strong>Cut LLM token costs for Hebrew chatbots with a small local model that deletes low-value words and prefixes, without losing the facts that matter.</strong>
  </p>

 <p>
  <img src="https://img.shields.io/badge/status-in%20development-orange" alt="Status: In development" />
  <img src="https://img.shields.io/badge/python-3.11%2B-blue" alt="Python 3.11+" />
  <img src="https://img.shields.io/badge/language-Hebrew-0038b8" alt="Language: Hebrew" />
  <img src="https://img.shields.io/badge/research-Prompt%20Compression-6C5CE7" alt="Research: Prompt Compression" />
  <img src="https://img.shields.io/badge/model-DictaBERT-2E8B57" alt="Model: DictaBERT" />
  <img src="https://img.shields.io/badge/ecosystem-Hugging%20Face-FFD21E?logo=huggingface&logoColor=black" alt="Ecosystem: Hugging Face" />
</p>

  <p>
    <sub>
      <strong>Developed by:</strong> Priel Krishtal & Liad Albocher
      <br>
      <strong>Academic Advisor:</strong> Dr. Yair Even-Zohar
    </sub>
  </p>

</div>

## Experiments & Modules
- **[Project Documents](./docs/)** - Reports and supporting project documents.

- **[Feasibility Test](./feasibility_test/)** - Experiments and benchmarks evaluating our hypothesis and POC

- **[Segmentation Check](./segmentation_check/)** - Testing and selcting the best text segmentation model(DictaBert-joint vs DictaBert-joint tiny) based on the segmentation results and latency

- **[Teacher Selection](./teacher_selection/)** - Scripts and notebooks for selecting and evaluating teacher models for distilation.
  
## Why

Hebrew costs about **1.5× more tokens than English** on current LLM tokenizers. Customer-service chatbots resend the conversation history and retrieved documents on every call, so Hebrew-speaking businesses pay that premium again and again. Existing compressors are trained on English. In our tests the standard tool, LLMLingua-2, loses accuracy in Hebrew, mostly on negations and conditions.

![Hebrew/English token ratio by tokenizer](feasibility_test/results/01_tokenizer_ratios.png)

## What we're building

A compressor that runs locally between a chatbot backend and the LLM API, and shortens each request before it is sent:

```
chat history + retrieved docs ──► [ Hebrew compressor ] ──► shorter prompt ──► LLM API
                                     │
                                     ├─ splits words into morphemes (ו + ה + לקוח)
                                     ├─ keeps or drops each unit (small Hebrew BERT)
                                     └─ always keeps numbers, dates, names, negations
```

- **Deletion only:** the compressor never rewrites, so it cannot invent facts.
- **Morpheme-level:** Hebrew prefixes (ו ה ש ב ל כ מ) are separate units, which word-level tools can't handle.
- **Distilled:** a strong LLM "teacher" compresses many examples; a small student model learns to copy its decisions and runs in milliseconds, with no LLM call.


## License

TBD.