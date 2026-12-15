# CASCADe

**CASCADe** is a workspace for **SATB chorale harmonization** (Soprano, Alto, Tenor, Bass) that compares different *guardrail modes* for music generation. A small Transformer predicts the next chord, and a beam-search decoder picks the best sequence while enforcing (or relaxing) classic voice-leading rules. The key idea of CASCADe's **adaptive** mode: the model's own **uncertainty** decides how strictly the rules are applied at each beat.

The project has a **FastAPI** backend (model, rules, solver, score import) and a **React + Vite** frontend (chat-style UI, piano roll, sheet music, uncertainty charts, audio playback).

---

## Table of contents

1. [How it works](#how-it-works)
2. [Architecture diagrams](#architecture-diagrams)
3. [Project structure](#project-structure)
4. [Quick start (Windows Command Prompt)](#quick-start-windows-command-prompt)
5. [Quick start (PowerShell, macOS, Linux)](#quick-start-powershell-macos-linux)
6. [Using the app](#using-the-app)
7. [API reference](#api-reference)
8. [Tests and experiments](#tests-and-experiments)
9. [Configuration](#configuration)
10. [Troubleshooting](#troubleshooting)
11. [Data and publishing safety](#data-and-publishing-safety)

---

## How it works

For every beat of a chorale, CASCADe:

1. **Predicts** — the causal Transformer (`SATBTransformer`) outputs a probability distribution over the next S/A/T/B chord, and the top-K candidate chords are extracted.
2. **Measures uncertainty** — output entropy, top-2 margin, attention entropy and Monte-Carlo-dropout variance are computed (`core/model/uncertainty.py`).
3. **Scores the rules** — hard rules (voice range, crossing, chord membership) must always hold; soft rules (parallel fifths/octaves, exposed fifths/octaves, leap limit, dissonance resolution, upper spacing) add a weighted cost.
4. **Decodes** — a beam-search dynamic-programming decoder chooses the chord sequence minimising `model NLL + rule scale × rule cost`.

The **mode** controls the rule scale at each beat:

| Mode | Rule scale | Behaviour |
|---|---|---|
| `always_relaxed` | 0 | Soft rules ignored; the model alone decides |
| `strict` | ∞ | Any rule violation is forbidden |
| `fixed_soft` | 1 | Constant soft penalty on every beat |
| `scheduled` | 1.0 / 0.3 | Penalty alternates with the beat position (`step % 4`) |
| `adaptive` (**CASCADe**) | sigmoid of uncertainty | Strong rules when the model is *unsure*, relaxed when it is *confident* |

---

## Architecture diagrams

### 1. System overview

```mermaid
flowchart LR
    subgraph Browser["Frontend - React + Vite (127.0.0.1:5173)"]
        UI["App.jsx and components<br/>chat, piano roll, sheet, charts"]
        API["api/cascadeApi.js"]
        AUDIO["audio/satbPlayer.js<br/>Tone.js + piano/guitar/violin/double-bass samples"]
        UI --> API
        UI --> AUDIO
    end

    subgraph Server["Backend - FastAPI (127.0.0.1:8000)"]
        MAIN["api/main.py<br/>REST endpoints, CORS"]
        subgraph Core["core/"]
            DATA["data/<br/>chorale_loader, score_adapter, omr_pipeline"]
            MODEL["model/<br/>SATBTransformer, uncertainty"]
            RULES["rules/<br/>state, transition, evaluator"]
            SOLVER["solver/<br/>dp_decoder, repair_decoder"]
        end
        MAIN --> DATA
        MAIN --> MODEL
        MAIN --> SOLVER
        SOLVER --> MODEL
        SOLVER --> RULES
    end

    API -- "HTTP / JSON" --> MAIN
    CKPT[("satb_transformer.pt<br/>(not in Git)")] -.-> MODEL
    CORPUS[("music21 Bach corpus")] -.-> DATA
    HOMR["homr CLI<br/>(optional OMR)"] -.-> DATA
```

### 2. Generation pipeline (`/generate`, `/compare`)

```mermaid
sequenceDiagram
    participant U as User (browser)
    participant F as Frontend
    participant A as FastAPI
    participant M as SATBTransformer
    participant D as DP decoder
    participant R as Rule evaluator

    U->>F: Pick preset, mode, steps
    F->>A: POST /generate
    A->>M: Build teacher-forced steps
    M-->>A: Top-K chords + probabilities + uncertainty
    A->>D: decode_sequence(steps, mode, beam_width)
    loop every beat
        D->>R: evaluate_step(prev chord, candidate)
        R-->>D: hard violations, soft violations, cost
        D->>D: keep best beam nodes (NLL + scaled rule cost)
    end
    D-->>A: Best path + per-beat trace
    A-->>F: Result, summary, explanation cards
    F-->>U: Piano roll, sheet, uncertainty chart, audio
```

### 3. Adaptive guardrail decision (per beat)

```mermaid
flowchart TD
    S["Beat t: top-K candidate chords"] --> H{"Hard rules pass?<br/>range, crossing, membership"}
    H -- No --> X["Discard candidate"]
    H -- Yes --> U["Compute uncertainty u<br/>entropy / margin / MC-dropout"]
    U --> SC["scale = min + (1 - min) x sigmoid(k x (u - tau))"]
    SC --> C["cost = NLL + scale x weighted soft-rule cost"]
    C --> B["Keep best beam_width nodes"]
    B --> N["Next beat"]
```

### 4. Score upload and audit/repair flow

```mermaid
flowchart LR
    IN1["MIDI / MusicXML upload<br/>POST /upload-score"] --> AD["score_adapter<br/>normalize to beat x voice grid"]
    IN2["PDF / image upload<br/>POST /upload-pdf"] --> PDF["Render pages to PNG"]
    PDF --> OMR["homr OMR (background job)<br/>GET /omr-status/id"]
    OMR --> XML["MusicXML"]
    XML --> AD
    AD --> AUDIT["POST /audit-repair<br/>repair_decoder scores plausibility"]
    AUDIT --> FLAG["Flag low-probability / rule-breaking beats"]
    FLAG --> FIX["Anchored Viterbi repair of flagged beats"]
    FIX --> EXP["POST /export-score<br/>MIDI or MusicXML<br/>(original / repaired / active)"]
```

### 5. Frontend component map

```mermaid
flowchart TD
    App["App.jsx"] --> Sidebar
    App --> ChatThread
    App --> PromptComposer
    App --> TraceChat
    App --> CanvasDrawer
    App --> AblationLab
    CanvasDrawer --> PianoRoll
    CanvasDrawer --> MidiSheetCanvas
    CanvasDrawer --> SheetOverlay
    CanvasDrawer --> UncertaintyChart
    CanvasDrawer --> DpInspector
    CanvasDrawer --> SolverInspector
    CanvasDrawer --> AudioTransport
    PromptComposer --> ModeSelector
    PromptComposer --> ScoreUploader
    AudioTransport --> satbPlayer["audio/satbPlayer.js"]
    App --> cascadeApi["api/cascadeApi.js"]
```

---

## Project structure

```
CASCADe/
├── README.md
├── LICENSE
├── backend/
│   ├── requirements.txt
│   ├── api/main.py                  # FastAPI app: all endpoints, explanations, exports
│   ├── core/
│   │   ├── data/
│   │   │   ├── chorale_loader.py    # Bach chorales from music21 -> beat/voice grid
│   │   │   ├── score_adapter.py     # MIDI/MusicXML -> normalized SATB-style grid
│   │   │   └── omr_pipeline.py      # PDF/image -> MusicXML via isolated homr
│   │   ├── model/
│   │   │   ├── music_model.py       # Causal Transformer, top-K candidates, MC dropout
│   │   │   ├── uncertainty.py       # entropy, margin, attention, MC-dropout metrics
│   │   │   └── checkpoints/         # satb_transformer.pt goes here (git-ignored)
│   │   ├── rules/
│   │   │   ├── state_rules.py       # range, spacing, crossing, chord membership
│   │   │   ├── transition_rules.py  # parallels, leaps, dissonance resolution
│   │   │   ├── evaluator.py         # soft weights + per-mode rule scaling
│   │   │   └── general_rules.py     # rules for 2-, 3- and 4-voice scores
│   │   └── solver/
│   │       ├── dp_decoder.py        # beam-search / DP decoder
│   │       └── repair_decoder.py    # audit + anchored Viterbi repair
│   ├── experiments/                 # ablations, metrics, uncertainty validation
│   └── tests/                       # pytest suite
└── frontend/
    ├── package.json, vite.config.js, index.html
    ├── public/samples/              # piano, guitar, violin, double-bass mp3 samples
    └── src/
        ├── App.jsx, main.jsx
        ├── api/cascadeApi.js        # API client (base URL http://127.0.0.1:8000)
        ├── audio/satbPlayer.js      # Tone.js playback
        ├── components/              # UI components
        └── styles/                  # tokens.css, layout.css
```

---

## Quick start (Windows Command Prompt)

These steps use **cmd.exe** (Start menu -> type `cmd` -> Enter).

### 0. Prerequisites

- **Python 3.10+** (check: `py --version`)
- **Node.js 18+** and npm (check: `node --version` and `npm --version`)
- The trained checkpoint **`satb_transformer.pt`** placed at:
  `backend\core\model\checkpoints\satb_transformer.pt`
  (It is excluded from Git. Get it from an authorized source and create the `checkpoints` folder if it does not exist.)

### 1. Open the project folder

```bat
cd C:\path\to\CASCADe
```

### 2. One-time backend setup

```bat
cd backend
py -m venv .venv
.venv\Scripts\python.exe -m pip install --upgrade pip
.venv\Scripts\python.exe -m pip install -r requirements.txt
cd ..
```

### 3. One-time frontend setup

```bat
cd frontend
npm ci
cd ..
```

### 4. Start the backend (Command Prompt window #1)

```bat
cd C:\path\to\CASCADe\backend
.venv\Scripts\python.exe -m uvicorn api.main:app --reload --host 127.0.0.1 --port 8000
```

Wait for `Application startup complete`. Leave this window open.

### 5. Start the frontend (Command Prompt window #2)

Open a **new** Command Prompt window:

```bat
cd C:\path\to\CASCADe\frontend
npm run dev -- --host 127.0.0.1
```

### 6. Open the app

| What | URL |
|---|---|
| Web app | <http://127.0.0.1:5173/> |
| Interactive API docs (Swagger) | <http://127.0.0.1:8000/docs> |
| Health check | <http://127.0.0.1:8000/health> |

Stop either server with **Ctrl + C** in its window.

### Daily use (after setup)

Only steps 4 and 5 are needed each time.

---

## Quick start (PowerShell, macOS, Linux)

**Backend**

PowerShell:

```powershell
cd backend
py -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m uvicorn api.main:app --reload --host 127.0.0.1 --port 8000
```

macOS / Linux:

```sh
cd backend
python3 -m venv .venv
. .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m uvicorn api.main:app --reload --host 127.0.0.1 --port 8000
```

**Frontend** (second terminal, all platforms)

```sh
cd frontend
npm ci
npm run dev -- --host 127.0.0.1
```

Then open <http://127.0.0.1:5173/>.

---

## Using the app

1. **Pick a preset chorale** (the backend prepares five held-out Bach presets) and a **mode** (`Strict`, `Fixed Soft`, `Scheduled`, `Always-Relaxed`, or `CASCADe`).
2. **Generate** a harmonization, or **Compare** all five modes side by side on the same passage.
3. Inspect the result in the canvas: **piano roll**, **sheet music**, **uncertainty chart**, and the **DP / solver inspectors**.
4. **Ask questions** in the chat, e.g. *"Where was the AI least sure?"* or *"Which style rules changed?"*. The answer highlights the relevant beat.
5. **Play** the result with the audio transport (piano, guitar, violin or double bass samples).
6. **Upload your own score** (MIDI, MusicXML, or PDF/image via OMR), run **audit & repair**, then **export** the original or repaired version as MIDI or MusicXML.
7. Use the **Ablation Lab** to view benchmark results across modes.

### Musical co-composer studio (V2)

With an uploaded score open in the canvas:

- **Audit Notes | Harmony Coach** (left rail). The coach answers in musical terms: *Why this note change?*, *Keep original Soprano & re-voice inner parts*, *Show 3 harmonic alternatives*, or free text such as *"Keep E5 in Soprano here and fix the other voices"*, *"Don't touch the melody in measure 73"*, *"Allow the big leap in Soprano"*, *"What key is this in?"*. The Viterbi solver and `music21` supply every pitch and fact; the chat only narrates them.
- **Three alternatives per beat** (Smooth & Classical, Contrary Motion, Original-Anchored) with **Preview** (piano) and **Apply**. Pins, voice locks and local rule overrides re-solve live, never break the hard rules (range, crossing), and can be undone.
- **Score Layout** (`Grand Staff` / `Open Score`) and **Ensemble / Clefs** (`Choir SATB`, `Piano`, `String Quartet` with a Viola alto clef) re-engrave the score without re-uploading.
- **Diagnostics: Off** by default. Switch it on to reveal uncertainty, top-2 margin, tau and NLL in the inspector and coach.
- **Keys:** `Space` play/pause, `[` / `]` previous / next flagged beat.
- A small **taste profile** learns from your accept / keep / pick / pin choices (stored locally in `backend/data/preferences.db`, git-ignored). It never changes the model or the hard rules.

The coach works fully offline. If [Ollama](https://ollama.com) is running locally it can optionally rephrase the verified facts (set `CASCADE_OLLAMA_MODEL` to choose a model); replies that invent notes or mention solver jargon are discarded in favour of the built-in prose.

---

## API reference

| Method | Path | Purpose |
|---|---|---|
| GET | `/health` | Service and model status |
| GET | `/presets` | Available preset chorales |
| POST | `/generate` | Harmonize one preset in one mode |
| POST | `/compare` | Run all five modes on one preset |
| POST | `/ask` | Natural-language questions about a generated trace |
| GET | `/benchmarks` | Ablation benchmark summary |
| POST | `/upload-score` | Upload MIDI / MusicXML |
| POST | `/upload-pdf` | Upload PDF/image; starts an OMR job (202) |
| GET | `/omr-health` | Is the OMR (homr) runtime available? |
| GET | `/omr-status/{job_id}` | Poll an OMR job |
| GET | `/uploaded-scores`, `/uploaded-scores/{score_id}` | List / fetch uploaded scores |
| GET | `/uploads/{score_id}/page.png` | Rendered page image |
| POST | `/audit-repair` | Audit an uploaded score and repair flagged beats |
| POST | `/export-score` | Export as MIDI or MusicXML |
| POST | `/score/{id}/constraints`, `/score/{id}/constraints/undo` | Pin notes, lock voices, override rules (live re-solve) / undo |
| POST | `/score/{id}/alternatives`, `/score/{id}/apply-alternative` | Top-3 distinct voicings for a beat / commit one |
| POST | `/score/{id}/notation` | Re-engrave with `layout` and `ensemble_profile` |
| GET | `/ensemble-profiles` | Clefs and playable ranges per ensemble |
| POST | `/chat/musical` | Grounded harmony coach (explain / pin / alternatives / Q&A) |
| GET, POST | `/preferences/profile`, `/preferences/reset` | Personal taste profile |

Example request body for `/generate`:

```json
{
  "preset_id": "<id from /presets>",
  "mode": "adaptive",
  "generation_type": "teacher_forced",
  "num_steps": 16,
  "beam_width": 16
}
```

Try it in the browser at <http://127.0.0.1:8000/docs>.

---

## Tests and experiments

Run from the `backend` folder.

**Command Prompt**

```bat
cd backend
.venv\Scripts\python.exe -m pip install pytest httpx
.venv\Scripts\python.exe -m pytest tests
```

**macOS / Linux**

```sh
cd backend
. .venv/bin/activate
python -m pip install pytest httpx
python -m pytest tests
```

Experiments (outputs are written to `backend/experiments/outputs/`, which is git-ignored):

```bat
.venv\Scripts\python.exe -m experiments.run_ablation
.venv\Scripts\python.exe -m experiments.validate_uncertainty --start 225 --limit 50 --mc-passes 10 --seed 42
.venv\Scripts\python.exe -m experiments.evaluate_accuracy
```

`evaluate_accuracy` scores the Transformer's next-chord predictions on the 50 test chorales (add `--start 200 --limit 25` for the validation split): token accuracy (the training metric, overall and per voice), top-3 token accuracy, exact chord accuracy, candidate recall@48 (whether Bach's chord is among the decoder's 48 candidates) and per-voice perplexity. Results go to `outputs/model_accuracy.json`.

---

## Configuration

| Setting | Where | Default |
|---|---|---|
| Backend URL used by the UI | `API_BASE` in `frontend/src/api/cascadeApi.js` | `http://127.0.0.1:8000` |
| Allowed CORS origins | `backend/api/main.py` | `localhost:5173`, `127.0.0.1:5173` |
| Path to the `homr` OMR CLI | env var `HOMR_CLI_PATH` (else `.venv-omr` in the project) | auto-detected |
| OMR thread count | env var `CASCADE_OMR_THREADS` | automatic |
| Local Ollama model for coach prose (optional) | env var `CASCADE_OLLAMA_MODEL` (`CASCADE_OLLAMA_URL`, default `http://127.0.0.1:11434`) | off unless Ollama answers within 1.5 s |
| Preference database | env var `CASCADE_PREFERENCES_DB` | `backend/data/preferences.db` |
| Adaptive threshold tau | request field `adaptive_tau` | `0.6455` |
| Penalty weight | request field `penalty_weight` | `0.12` |
| Beam width | request field `beam_width` | `16` |

Setting an environment variable in Command Prompt (current window only):

```bat
set HOMR_CLI_PATH=C:\path\to\homr.exe
```

---

## Troubleshooting

| Problem | Fix |
|---|---|
| `'py' is not recognized` | Install Python from python.org and tick **Add to PATH**; or use `python` instead of `py`. |
| Backend fails with a missing-checkpoint error | Put `satb_transformer.pt` in `backend\core\model\checkpoints\`. |
| Frontend shows network / fetch errors | Make sure the backend window is running and <http://127.0.0.1:8000/health> responds. Use `127.0.0.1` (not another host) so CORS matches. |
| Port 8000 or 5173 already in use | Stop the other process, or change the port (and update `API_BASE` / CORS if you change the backend port). |
| PDF/image upload says OMR unavailable | Install `homr` in a separate environment and set `HOMR_CLI_PATH`; check `/omr-health`. |
| `npm ci` fails | Confirm Node 18+; delete `frontend\node_modules` and retry. |

---

## Data and publishing safety

The root `.gitignore` excludes local environment files and credentials, local datasets and databases, model checkpoints, generated experiment outputs, development dependencies, and build/cache artifacts. Keep private datasets, access tokens, keys, and credentials out of source files and commits. Use `.env.example` for placeholder variable names only; never put real values in it.
