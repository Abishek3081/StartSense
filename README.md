# StartSense

**Evidence-grounded engineering onboarding and knowledge transfer.**

StartSense helps new engineers explore a project's documentation, follow a role-specific learning path, ask a local AI tutor, check their understanding and prepare targeted questions for senior review.

The idea came from my software development internship at Vayuna Technologies, where senior engineers spent three days introducing incoming interns to project knowledge. StartSense explores how self-service onboarding could reserve senior engineers' time for unresolved questions rather than repeat introductory explanations. No actual time or cost reduction has been measured.

## What it does

- Ingests supported text/code files and text-based PDFs with traceable chunks.
- Compares BM25, exact dense cosine retrieval and reciprocal rank fusion (RRF).
- Uses a local Qwen3 model via Ollama to produce cited answers or withhold unsupported claims.
- Builds learning paths for ML, backend and QA engineers using authored role templates and retrieved passages.
- Grades reviewed multiple-choice assessments and records incorrect/skipped topics.
- Persists progress in a local Streamlit workspace and supports a deduplicated, exportable review queue.
- Checkpoints RAG evaluations after each case so failed requests can be resumed.

## Architecture

```mermaid
flowchart TD
    A["Project documents"] --> B["Parse and chunk, preserve source offsets"]
    B --> C["BM25 index"]
    B --> D["MiniLM embeddings / NumPy cosine"]
    C --> E["Reciprocal rank fusion"]
    D --> E
    E --> F["Top-k candidate evidence"]
    F --> G["Ollama / Qwen3"]
    G --> H["JSON and citation validation"]
    H --> I["Answer or withhold response"]
    C --> J["Role-specific learning path"]
    F --> K["Search and browse"]
    J --> L["Reviewed question bank"]
    L --> M["Grade and identify gaps"]
    M --> N["Local review queue"]
    I --> N
    K --> O["Streamlit workspace"]
    J --> O
    N --> O
```

The interface also supports direct BM25-only search and learning tasks without model generation. Passage matches are candidates, not validated summaries; the tutor checks quoted text and source identity but cannot prove that every inference is correct.

## Evaluation

| Extended development benchmark (12 cases) | Actual result |
|---|---:|
| Requests completed | 12/12 |
| Correct supported answers (assistant-reviewed) | 9/9 |
| Reasoned abstentions on unanswerable cases | 2/3 |
| Validation fallback on remaining unanswerable case | 1/3 |
| Final output status matches expected status | 12/12 |
| Mean local CPU response latency | 61.33 s |
| Median response latency | 55.11 s |

The third unanswerable case produced an invalid response structure, so the validator withheld the answer. This is not counted as a reasoned model abstention. These are small, authored development questions on one project corpus, not an independent generalization benchmark. See [evaluation notes](docs/evaluation.md) and the [actual run report](docs/grounding_extended_run.json).

The initial retrieval experiment compared BM25, dense and hybrid retrieval using 15 author-created questions and source-level Recall@3 and MRR@3. See [evaluation notes](docs/evaluation.md) for its distinct scope.

## Quick start (Windows)

Python 3.13 was used for this project. Run from the repository root:
```powershell
py -3.13 -m venv .venv
Set-ExecutionPolicy -Scope Process -ExecutionPolicy RemoteSigned
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pip install -r requirements-ui.txt
python -m startsense build demo_corpus
python -m unittest discover -s tests -v
python -m streamlit run app.py
```

The local workspace opens at http://127.0.0.1:8501 by default. BM25 search, learning paths, assessments and the review queue work without Ollama. See the next section for the AI tutor.

### Enable semantic retrieval and the local tutor

Install the optional CPU embedding dependencies and build the semantic index. The first build requires an internet connection for the pretrained model download:
```powershell
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements-semantic.txt
python -m startsense build demo_corpus --semantic
```

Install and start [Ollama](https://ollama.com/), then run:
```powershell
ollama pull qwen3:4b-instruct
ollama list
```

After the embedding model has been downloaded, offline mode avoids unnecessary model metadata requests:
```powershell
$env:HF_HUB_OFFLINE = "1"
$env:TRANSFORMERS_OFFLINE = "1"
python -m startsense.kt --k 3 ask "How is the operating threshold selected?"
python -m streamlit run app.py
```

Select Hybrid retrieval in the AI tutor. Local CPU answers can take about a minute or longer. If the semantic model isn't cached, use BM25 or complete its initial online download. The app defaults to offline embedding mode.

### Reproduce evaluations

```powershell
python -m startsense evaluate --modes bm25 dense hybrid --k 3
python -m startsense.kt --k 3 evaluate --cases evaluation/grounding_extended.json --output reports/grounding_extended_review.json
```

Re-running the second command resumes the saved checkpoint if the corpus, question bank and prompt fingerprint match. For a changed generation configuration, use a new output path even if the checkpoint code does not detect that change. Review claim correctness and citations manually; a source quotation alone is not proof of entailment.

## Project structure

```text
StartSense/
  app.py                      # Streamlit interface
  startsense/                 # ingestion, retrieval, tutor, onboarding, workspace
  demo_corpus/                 # original public-demo project notes
  evaluation/                  # authored retrieval and RAG cases
  onboarding/                  # reviewed InspectIQ assessment bank
  tests/                       # automated test suite
  docs/                        # architecture context and evaluation evidence
```

Local indices and progress/assessment reports are excluded from Git. The demo corpus is based on my public [InspectIQ](https://github.com/Abishek3081/InspectIQ) research prototype, not Vayuna documents. Assessment items are manually authored and checked against exact indexed source passages. For other projects, create and review the corresponding question bank.

## Current limitations

- Local, single-user research prototype; no authentication, permissions, enterprise integrations or real message delivery.
- CPU generation is slow; embedding retrieval and authored assessments avoid unnecessary generation.
- Retrieved learning passages are not guaranteed relevant or complete. No automated guarantee of factual entailment or prompt-injection immunity.
- The original broad AI briefing sometimes over-abstained; the web learning path uses source-linked evidence instead.
- Small demonstration corpus and authored development questions; no measured onboarding time savings or production validation.
- Text-based PDFs only, no OCR. Do not index secrets or confidential project materials without authorization.
- Containerization and a larger independent evaluation are future work.

## Author

Abishek A — B.Tech Electronics and Computer Engineering (AI & Data Science).  
[GitHub](https://github.com/Abishek3081)
