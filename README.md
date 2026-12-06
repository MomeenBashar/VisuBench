# VisuBench AI — Counterfactual Visual Reasoning Benchmark Platform

**VisuBench AI** is an automated Visual Task Factory that generates synthetic bar-chart visual reasoning tasks, creates minimal single-bar counterfactual variants, **independently verifies ground truth directly from rendered image pixels using OpenCV**, evaluates multimodal AI models, and diagnoses their weaknesses (**Pairwise Consistency** vs. **Visual Blindness**).

## Phase 1 Implemented Components
1. **Randomized Bar-Chart Generator** (`visubench/factory/chart_generator.py`) — seeded reproducible datasets across 8 domains.
2. **Single-Bar Counterfactual Mutator** (`visubench/factory/mutator.py`) — alters exactly one bar value on a fixed y-axis scale to cleanly flip ground truth.
3. **Question & Symbolic Ground-Truth Generator** (`visubench/factory/questions.py`) — supports `maximum`, `minimum`, and `comparison` visual reasoning tasks.
4. **Deterministic Matplotlib + Pillow Renderer** (`visubench/factory/renderer.py`) — crisp 900×560 RGB PNG output.
5. **Strictly Isolated OpenCV Visual Verifier** (`visubench/verifier/cv_verifier.py`) — zero access to generator metadata; independently extracts bar heights from pixels, derives answers, validates single-bar pixel-diff isolation, and renders a 3-panel visual proof triptych.
6. **Pluggable Multimodal Model Adapter** (`visubench/evaluator/adapters.py`) — supports Gemini, OpenAI, OpenRouter, Anthropic, Ollama, plus deterministic offline Mock VLM profiles when API credentials are unavailable.
7. **Answer Normalization & Deterministic Scoring** (`visubench/evaluator/normalizer.py`) — parses JSON, fenced JSON, exact text, and prose conclusions cleanly.
8. **Counterfactual Metrics & Weakness Diagnosis** (`visubench/analytics/metrics.py`) — Base Accuracy, CF Accuracy, Pairwise Consistency, Accuracy Drop, Visual Blindness Rate, Conditional Blindness, and breakdowns by question type and mutation strategy.
9. **SQLite Storage + JSONL Export** (`visubench/storage/db.py`) + **FastAPI Service** (`visubench/api/main.py`) + **Streamlit Workbench** (`app/streamlit_app.py`).

## Quickstart

### 1. Run Automated Tests
```bash
.venv/bin/pytest -v
```

### 2. Configure Gemini API Key via `.env` (Gitignored)
Copy `.env.example` to `.env` (already listed in `.gitignore`) and set `GEMINI_API_KEY`:
```bash
cp .env.example .env
# Edit .env and set GEMINI_API_KEY=...
```
VisuBench AI loads `.env` automatically for CLI, FastAPI, and Streamlit (shell `export GEMINI_API_KEY=...` also works and takes precedence).

Test the official Google GenAI SDK connection:
```bash
.venv/bin/python scripts/run_pipeline.py --test-gemini --gemini-model gemini-3.5-flash-lite
```

Run a 3-pair smoke test first, then expand to the full 24-pair benchmark (reusing cached responses):
```bash
.venv/bin/python scripts/run_pipeline.py --run-id run_42_3613e2 --models gemini-3.5-flash-lite --max-pairs 3
.venv/bin/python scripts/run_pipeline.py --run-id run_42_3613e2 --models gemini-3.5-flash-lite
```

### 3. Launch the Streamlit Workbench
```bash
.venv/bin/streamlit run app/streamlit_app.py --server.port 8501
```

### 4. (Optional) Launch the FastAPI Backend
```bash
.venv/bin/uvicorn visubench.api.main:app --reload --port 8000
```

