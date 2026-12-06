# VisuBench AI

**Counterfactual Visual Reasoning Benchmark Platform with Independent OpenCV Verification**

Built for the **Innodata AI Hackathon (Hack2Skill)** — Visual Task Factory Challenge.

VisuBench AI generates controlled visual reasoning challenges, independently verifies ground truth directly from rendered image pixels, evaluates real multimodal AI models (Google Gemini via the official GenAI SDK), and diagnoses **Visual Blindness** — cases where a model fails to update its answer after a single visual fact changes.

---

## 1. The Problem We Solve

Existing multimodal AI benchmarks suffer from three structural weaknesses:

1. **Benchmark Contamination:** Static public datasets leak into pretraining corpora, rewarding memorization over visual perception.
2. **Shortcut Learning & Language Priors:** A model can score high on isolated images by guessing from text patterns or chart defaults without truly reading the pixels.
3. **Unverified Synthetic Ground Truth:** Synthetic benchmarks without independent pixel validation risk silent label drift whenever rendered visuals do not match the generator specification.

**VisuBench AI** addresses all three through **counterfactual visual pairs** gated by a **strictly isolated OpenCV pixel verifier**.

---

## 2. Architecture Overview

```text
┌───────────────────────────────────────────────────────────────────────────┐
│  VisuBench AI Workbench (Streamlit — app/streamlit_app.py)                │
│  Simple Mode (Judges/Demos) & Expert Mode (Telemetry, Audits, Exports)    │
│  Overview │ Run Evaluation │ Visual Verification │ AI Performance │       │
│  Discover AI Weaknesses │ About VisuBench                                 │
└──────────────────────────────────┬────────────────────────────────────────┘
                                   │
┌──────────────────────────────────▼────────────────────────────────────────┐
│  Core Pipeline & Optional REST API (visubench/pipeline.py, api/main.py)   │
└──────┬───────────────────────────┬──────────────────────────┬─────────────┘
       │                           │                          │
┌──────▼──────────────┐  ┌─────────▼──────────────┐  ┌────────▼─────────────┐
│ 1. TASK FACTORY     │  │ 2. INDEPENDENT GATE    │  │ 3. EVAL & ANALYTICS  │
│ visubench/factory/  │  │ visubench/verifier/    │  │ evaluator/ analytics/│
│                     │  │                        │  │                      │
│ • Seeded datasets   │─▶│ • Zero generator       │─▶│ • Google GenAI SDK   │
│ • Single-bar        │  │   metadata access      │  │   (Gemini) + Mock    │
│   counterfactual    │  │ • HSV + contour bar    │  │ • JSON normalizer    │
│   mutator           │  │   height extraction    │  │ • Pairwise Metrics   │
│ • Matplotlib/Pillow │  │ • Pixel-diff isolation │  │ • Failure Evidence   │
│   deterministic PNG │  │ • 3-panel proof image  │  │ • HTML/MD Reports    │
└──────┬──────────────┘  └─────────┬──────────────┘  └────────┬─────────────┘
       │                           │                          │
       └───────────────────────────▼──────────────────────────┘
                SQLite Store + Local Assets (visubench/storage/db.py)
                Runs · Task Pairs · Verification Audits · Eval Cache
```

### Core Modules
- `visubench/factory/` — Seeded randomized bar-chart datasets (`chart_generator.py`), single-bar counterfactual mutations (`mutator.py`), symbolic question/answer generation (`questions.py`), and deterministic 900×560 RGB PNG rendering (`renderer.py`).
- `visubench/verifier/cv_verifier.py` — Strictly isolated OpenCV + NumPy pixel verifier (enforced by AST unit tests to never import `visubench.factory` or reference `BarChartSpec`).
- `visubench/evaluator/` — Pluggable `VLMAdapter` interface (`adapters.py`), deterministic JSON/prose normalizer (`normalizer.py`), and verified-ground-truth evaluation runner with SQLite caching (`runner.py`).
- `visubench/analytics/` — Counterfactual metric calculations (`metrics.py`), visual failure & audit evidence extraction (`diagnostics.py`), and standalone HTML/Markdown report export (`report.py`).
- `visubench/storage/db.py` — SQLite (WAL mode) persistence for runs, task pairs, evaluation outcomes, valid-response cache, and JSONL dataset export.
- `visubench/api/main.py` — FastAPI REST service exposing generation, evaluation, Gemini connection testing, corruption demos, dataset JSONL export, and report downloads.
- `app/` — Responsive light-mode Streamlit workbench (`streamlit_app.py`, `pages_views.py`, `ui_theme.py`).

---

## 3. How Counterfactual Generation & Independent Verification Work

### Counterfactual Task Generation
1. **Base Chart:** Generates 4–6 distinct categories across 8 realistic domains on a fixed `y_max` scale with clear value separation.
2. **Question Types:** Produces `maximum` (*Highest Value*), `minimum` (*Lowest Value*), and `comparison` (*Direct Comparison*) questions.
3. **Single-Bar Mutation:** Mutates **exactly one bar value** on the **identical fixed y-axis scale** across 6 strategies (`boost_challenger`, `drop_leader`, `drop_challenger`, `boost_minimum`, `flip_comparison_boost`, `flip_comparison_drop`) so the ground-truth answer cleanly flips while every other bar stays pixel-identical.

### Independent OpenCV Verification Gate
`verify_bar_chart_pair()` receives **only** `PublicVerificationContract` (image file paths, visible category order, question type, and claimed symbolic answers — never numeric bar values or renderer coordinates):
1. **Pixel Extraction:** Isolates saturated bar rectangles from the rendered PNGs using HSV thresholding, morphological cleanup, and contour solidity checks.
2. **Geometry & Legibility Gate:** Verifies expected bar count, uniform widths, aligned baselines, non-overlapping spacing, and minimum pixel visibility.
3. **Independent Ground-Truth Derivation:** Computes Base and Counterfactual answers directly from detected pixel bar heights and verifies clear separation margins (`≥ 6 px`).
4. **Single-Bar Pixel-Diff Isolation:** Runs `cv2.absdiff` across the full image and verifies that **exactly one bar column** changed height and `≥ 90%` of all changed pixels fall strictly inside that mutated bar's column.
5. **Visual Proof Output:** Renders a 3-panel verification proof triptych (`Original CV Proof | Modified CV Proof | Pixel-Diff Isolation`). Any task failing any check is **REJECTED** (demonstrable live via 3 adversarial corruption tests: swapped labels, two-bar mutations, and visual occlusion).

---

## 4. Model Evaluation & Counterfactual Metrics

Each verified pair is evaluated on both the Original and Modified images using the identical question prompt and graded strictly against independently verified ground truth:

| Simple Mode Label | Technical Metric | Definition |
| :--- | :--- | :--- |
| **Original Image Understanding** | Base Accuracy | % of original images answered correctly |
| **Changed Image Understanding** | Counterfactual Accuracy | % of modified images answered correctly |
| **Both Images Correct** | Pairwise Consistency | % of pairs where **both** original and modified images are answered correctly |
| **Missed Visual Changes** | Visual Blindness Rate | % of answer-flipped pairs where the model repeated its identical prior answer |

- **Strict Real vs. Mock Separation:** Real API runs (`evaluation_mode="real"`) and offline simulated demo baselines (`evaluation_mode="mock"`) are always explicitly labeled, filtered separately by default, and never mixed into exported Real API reports.
- **SQLite Caching:** Valid, parseable API responses are cached in SQLite (`model_cache`) keyed by model ID, image SHA-256 hash, and prompt. Malformed/unparseable responses are never cached. Running a 3-pair smoke test first automatically caches those 6 images when expanding to the full 24-pair benchmark.

---

## 5. Local Setup & Running the Project

### Prerequisites
- Python 3.11+

### Install Dependencies
```bash
git clone <your-repo-url>
cd VisuBench
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### Configure Gemini API Key (Optional — Required for Real Gemini Runs)
VisuBench AI uses the official **`google-genai`** SDK and reads `GEMINI_API_KEY` securely from:
1. Shell environment variables (`export GEMINI_API_KEY="..."`), or
2. A local gitignored `.env` file (auto-loaded on startup), or
3. Streamlit Secrets (`st.secrets["GEMINI_API_KEY"]`) when hosted on Streamlit Community Cloud.

To configure locally via `.env`:
```bash
cp .env.example .env
# Edit .env and set GEMINI_API_KEY=<your-key>
```

Verify your Gemini connection (default model: `gemini-3.5-flash-lite`):
```bash
.venv/bin/python scripts/run_pipeline.py --test-gemini --gemini-model gemini-3.5-flash-lite
```

### Launch the Streamlit Workbench
```bash
.venv/bin/streamlit run app/streamlit_app.py --server.port 8501
```
Open `http://localhost:8501`. On a fresh install with no local database, click **Create 12-Pair Starter Suite** on the Overview page to generate and verify your first suite immediately.

### Optional: Run the FastAPI Server or CLI Pipeline
```bash
# FastAPI REST API (Swagger UI at http://localhost:8000/docs)
.venv/bin/uvicorn visubench.api.main:app --reload --port 8000

# End-to-end CLI pipeline (generates 24 verified pairs + mock baseline evaluation)
.venv/bin/python scripts/run_pipeline.py --num-tasks 24 --seed 42

# Evaluate real Gemini on an existing run (3-pair smoke test, then full 24 pairs)
.venv/bin/python scripts/run_pipeline.py --run-id <RUN_ID> --models gemini-3.5-flash-lite --max-pairs 3
.venv/bin/python scripts/run_pipeline.py --run-id <RUN_ID> --models gemini-3.5-flash-lite
```

---

## 6. Deploying to Streamlit Community Cloud

VisuBench AI is configured for direct deployment on **Streamlit Community Cloud**:

1. Push your repository to GitHub (confirm `.env`, `.streamlit/secrets.toml`, and `data/` remain ignored via `.gitignore`).
2. In [share.streamlit.io](https://share.streamlit.io), click **New app** and configure:
   - **Repository / Branch:** your repo and `main`
   - **Main file path:** `app/streamlit_app.py`
3. Open **App settings → Secrets** and add:
   ```toml
   GEMINI_API_KEY = "your-gemini-api-key-here"
   ```
4. Click **Deploy**. Streamlit automatically installs `requirements.txt` (including `opencv-python-headless` for headless Linux containers) and applies `.streamlit/config.toml`.
5. On first boot (empty database), use the **Create 12-Pair Starter Suite** button on the Overview page (or **Run Evaluation → Create a New Verified Challenge Suite**).

### Hosted Storage & Persistence Note
VisuBench AI stores generated suites, PNG artifacts, evaluation outcomes, and response caches in a local SQLite database (`data/visubench.db`, overridable via `VISUBENCH_DATA_DIR`). On ephemeral container platforms like Streamlit Community Cloud, local filesystem contents reset when the container sleeps or redeploys. Always use the built-in **Download Real AI Report (HTML / Markdown)** and **Export Verified Dataset (JSONL)** buttons to save permanent copies of benchmark runs.

---

## 7. Running the Automated Test Suite

```bash
.venv/bin/pytest -v
```

Test coverage includes:
- `tests/test_generation_and_mutation.py` — reproducible datasets, single-bar mutations across all 3 question types, deterministic PNG rendering.
- `tests/test_verification.py` — AST isolation check on `cv_verifier.py`, 24-pair pixel verification, and rejection of swapped labels, multi-bar mutations, and visual occlusion.
- `tests/test_pipeline_and_metrics.py` — answer normalization, 21-task end-to-end pipeline, JSONL export, and metric partitioning.
- `tests/test_gemini_integration.py` — official `google-genai` SDK multimodal payloads, API key redaction, small-to-full batch cache reuse, rate-limit retries, and REAL vs. MOCK separation.
- `tests/test_reports_and_diagnostics.py` — failure evidence extraction, HTML/Markdown report completeness, and zero mock leakage into REAL reports.
- `tests/test_reliability_and_fresh_install.py` — fresh-install empty-database onboarding across all 6 pages, input validation, duplicate suite disambiguation, malformed-response cache protection, and `st.secrets` fallback.
- `tests/test_ui_redesign.py` — all 6 navigation pages in Simple & Expert modes, 3-image comparison, all 3 corruption tests, and friendly metric views.
- `tests/test_api.py` — FastAPI health, models, generate, evaluate, export, and corrupt-demo endpoints.
