# Evaluation and scope

## Extended RAG development run

The December 13, 2026 run completed all 12 new authored questions against the InspectIQ demo corpus (7 source documents, 15 indexed chunks). Model: local Qwen3 4B Instruct via Ollama, MiniLM embeddings, hybrid retrieval, k=3. The simplified JSON-generation configuration used temperature 0, context 4096, output limit 2048 and request timeout 240 seconds. These values describe the user-reported working configuration, not model training. The raw checkpoint is preserved as [grounding_extended_run.json](grounding_extended_run.json). Its human review fields remain null; independent human review has not occurred.

| Case | Result from assistant review | Latency (s) |
|---|---|---:|
| e01 | Correct image dimensions; supporting quote | 92.40 |
| e02 | Correct patch bank limit; supporting quote | 58.93 |
| e03 | Correct frozen encoder answer; supporting quote | 50.55 |
| e04 | Correct HTTP 503; unnecessary missing-information caveat | 54.63 |
| e05 | Correct image retention answer; supporting quote | 55.59 |
| e06 | Correct artifact filenames; supporting quote | 49.12 |
| e07 | Correct one missed defect; quote interpreted in source context | 62.84 |
| e08 | Correct timing definition and network exclusion; redundant claim | 79.48 |
| e09 | Correct FastAPI and SQLite; two sources | 74.82 |
| e10 | Explicit insufficient-evidence reason; no invented owner | 52.71 |
| e11 | Validation fallback: invalid structure; no answer supplied | 52.15 |
| e12 | Explicit insufficient-evidence reason; no invented region | 52.75 |

9/9 answerable questions were answered correctly in the assistant review; all nine had contextually supporting citations. Of the three unanswerable questions, two produced explicit abstentions and one was suppressed by the structure validator. The final status matched the expected status 12/12 times, but that does not imply 100% model accuracy: the fallback was a generation/structure quality failure.

Mean latency 61.33 s; median 55.11 s; range 49.12–92.40 s; total approximately 736 seconds. These are end-to-end per-case timings (retrieval plus generation) on the user's CPU. They exclude initial embedding model load and are not a production throughput test. No transport/request errors were recorded in this run.

## Earlier development runs

The initial retrieval experiment used 15 authored questions and a prior version of the same corpus. Reported source-level metrics:

| Method | Recall@3 | MRR@3 |
|---|---:|---:|
| BM25 | 1.000 | 0.789 |
| Dense | 0.967 | 0.833 |
| Hybrid | 1.000 | 0.933 |

Multiple matching chunks from one source count as one retrieved relevant source. Query timing for dense/hybrid includes query embedding, not initial model loading. RRF combines ranks rather than probabilities.

An earlier six-case RAG development run used a slightly different prompt and was reviewed as four supported answers and two explicit abstentions (mean 56.89 s). It is not pooled with the extended run because configuration changed.

## Threats to validity

All questions are authored on an existing small demo corpus; the evaluator also helped implement the project. Different prompts and a single domain cannot establish generalization or prove absence of hallucinations. Quote matching and expected status are not semantic correctness metrics. The system intentionally withholds invalid structures, which can inflate status-match rates. Independent human review, harder cases across unrelated corpora, injection tests, accessibility tests and user-based time measurements are future work.
