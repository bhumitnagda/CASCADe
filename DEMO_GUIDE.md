# CASCADe  Demo & Navigation Guide

Use this as a presenter's cheat sheet: how to start, what every part of the screen does, a demo script, and answers to likely questions.

---

## 1. The 30-second pitch

> CASCADe harmonizes Bach-style four-part chorales (Soprano, Alto, Tenor, Bass). A small Transformer suggests the next chord, and a beam-search (Viterbi/DP) solver picks the final sequence while enforcing music-theory rules.
> **The new idea:** the strictness of the style rules is not fixed. It adapts to the model's own **uncertainty**: when the AI is unsure, the rules get stricter; when it is confident, it is allowed small stylistic liberties. Hard rules (range, voice crossing, chord membership) are never broken.
> On top of that, you can upload your own score, have it audited and repaired, and talk to a **Harmony Coach** about the changes.

**Five guardrail modes** (shown everywhere in the UI):

| UI name | What it means | One-liner |
|---|---|---|
| **CASCADe** (adaptive) | Rule strength = sigmoid of uncertainty | "Adapts to AI confidence" |
| **Strict** | Any rule violation forbidden | "Never bends rules" |
| **Fixed Soft** | Same penalty on every beat | "Same penalty always" |
| **Scheduled** | Strong on beat 1, weaker on others (`step % 4`) | "Fixed beat timer" |
| **Always-Relaxed** | Style rules ignored, model alone | "No style rules" |

---

## 2. Starting the app (before the audience arrives)

1. Make sure `backend/core/model/checkpoints/satb_transformer.pt` exists (it is not in Git).
2. Terminal 1 (backend):
   ```
   cd backend
   .venv\Scripts\python.exe -m uvicorn api.main:app --reload --host 127.0.0.1 --port 8000
   ```
   Wait for `Application startup complete`.
3. Terminal 2 (frontend):
   ```
   cd frontend
   npm run dev -- --host 127.0.0.1
   ```
4. Open **http://127.0.0.1:5173/**.
5. Check the bottom-left of the sidebar: it must say **API Status: Connected** (green).
   If it says **Demo Mode**, the backend is not reachable and you're seeing canned offline data — fix that before presenting.
6. Optional backup tab: **http://127.0.0.1:8000/docs** (Swagger, every endpoint is clickable).
7. Have a MIDI or MusicXML file ready on your desktop for the upload part.

Tip: click **New Session** before the demo so you start on the clean home screen.

---

## 3. Screen map (what each "nav" element is)

### 3.1 Left sidebar (the main navbar)

Top to bottom:

| Element | What it does |
|---|---|
| **CASCADe logo + ‹ / › arrow** | Collapse / expand the sidebar (it auto-collapses when the canvas opens). |
| **+ New Session** | Clears chat, results and canvas; starts a fresh session. |
| **Bach Benchmarks** | The 5 held-out Bach chorale presets. **One click = generate immediately** with the currently selected mode and open the canvas. Shows "Generating…" while it runs. |
| **Recent sessions** | Up to 8 past sessions, stored in the browser (localStorage). Click to reopen. **⋮ menu** → Rename / Delete. |
| **Ablation Lab** (flask icon, footer) | Switches to the benchmark/research view (Section 3.5). |
| **API Status** (footer) | Green = Connected to FastAPI; "Demo Mode" = offline fallback data. |

### 3.2 Home screen / conversation pane (centre)

- Title **"Explore Adaptive Music Guardrails"**, the prompt box, and **4 starter chips**:
  1. *Harmonize Bach BWV 2.6 with CASCADe* → generate
  2. *Compare Strict vs CASCADe audio differences* → compare
  3. *Inspect why Beat 6 relaxed a soft rule* → question (see Known issues)
  4. *Show 50-chorale ablation & Pareto results* → opens Ablation Lab
- Chips only **fill** the prompt box; press Send.
- For generate/compare, the assistant **asks for confirmation** — reply **"Yes"** (or "No" to cancel).
- **Top bar** (when canvas is closed): *Active · <mode>* badge, **Open Canvas** button, and **Bach 100 Ref: 6.62%** (real Bach chorales break soft rules 6.62% of the time — the "human" reference).

### 3.3 Prompt composer (the input box)

| Control | What it does |
|---|---|
| **+ (Add files)** → *Upload files* | Upload a **MIDI or MusicXML** score (`.mid .midi .musicxml .mxl .xml`). |
| **Mode selector** | Picks the guardrail mode for the **next** generation (resets to CASCADe after generating). For an uploaded score it re-runs the audit in the new mode. |
| **Parameters** | **Caution limit** (= τ, tau, uncertainty threshold, default 0.6455) and **Penalty strength** (default 0.12). |
| **Send ↑** | Submit. |

### 3.4 The Canvas / Interactive Studio (opens on the right)

Opens via a preset click, **Open Canvas**, or after an upload. **Close Canvas** (top-right) returns to the chat.

**Studio top bar:** score title + meta, *Active · mode*, *Bach 100 Ref*, **Play/Pause**, **Close Canvas**.
For uploaded scores also: **Sheet Score | Piano Roll | Confidence** view switch and **zoom** (Fit / 75% / 100% / 125%).

#### A. When a Bach preset is open (generated run)
Centre has two tabs:
- **Piano Roll & Uncertainty**
  - *Four-Voice SATB Piano Roll* — click any beat to sync notes, chart and explanation.
  - *AI Uncertainty and Rule Strictness* chart — blue = uncertainty %, amber = rule strictness, line = caution limit (τ). **This is the core visual of the idea:** where uncertainty crosses τ, strictness goes up.
- **DP Solver & Guardrails**
  - *Viterbi Beam-Search Graph* — blue path = chosen notes, red = unsafe option pruned, amber = rule adapted.
  - *Core Safety Rules (Never Broken)* — Voice Range, Voice Spacing, Chord Membership: "Always Locked".
  - *Minor Style Rules (Adapt to Confidence)* — parallels, leaps, etc. per beat.
  - Stats: Safety Errors, Style Liberties (target < 6.6%), Invalid chords blocked, Solver Speed.

Left rail: the run's narrative. Right inspector: **Playback**, **Strict | CASCADe** track switch (after a comparison), **Score & Tempo**, **Voices & Parts** (Mute / Solo per voice).

#### B. When an uploaded score is open (V2 musical studio)
**Left rail** has two tabs:
- **Audit Notes** — audit summary (clean / liberties / flagged), *Fidelity to original*, the list of natural musical liberties that were preserved, and **Needs attention** cards. Each card: original → suggested note per voice, and buttons **Jump to Beat · Hear Loop · Magnify Defect · Apply Fix / Use Original**. Small chat box at the bottom ("Ask about a beat or fix…").
- **Harmony Coach** — chat about the selected beat. Quick chips: *Why this note change?*, *Keep original Soprano & re-voice inner parts*, *Show 3 harmonic alternatives*. Free text works too: "Keep E5 in Soprano here and fix the other voices", "Don't touch the melody in measure 73", "Allow the big leap in Soprano", "What key is this in?". Alternatives (Smooth & Classical, Contrary Motion, Original-Anchored) have **Preview** and **Apply**; changes can be undone.

**Centre toolbar:** **Score Layout** (Grand Staff / Open Score 4-staff), **Ensemble / Clefs** (Choir SATB / Piano / String Quartet — Viola gets an alto clef), **Diagnostics: Off/On** (shows uncertainty, top-2 margin, τ, NLL).

**Right inspector:** Playback (Original vs Repaired, Loop Issue, Magnify Defect = play original then repaired), Score & Tempo, **Bar & Defect Map** (click M#·B# to jump), Voices & Parts (Mute/Solo), Selected Defect, **Musical Reading** (plain-English explanation of the selected beat), and a **Taste profile** footer after ≥3 choices (Reset button).

### 3.5 Ablation Lab (research view)

Opened from the sidebar footer or "ablation/Pareto" prompts. Sections:
1. **5-Mode Comparison** — over 50 chorales: NLL/step (lower = more natural), Soft-Rule Violation Rate, Hard Violations, latency. Reference: Bach 6.62%.
2. **Pareto Frontier** — soft-rule rate vs. NLL; the **star** is CASCADe's calibrated setting (best trade-off).
3. **Uncertainty Metric Validation** — which uncertainty signal (Top-2 Margin, Entropy, Attention Entropy, MC Dropout) best predicts errors (Chord-Error AUROC, Soft-Rule AUROC).
4. **Mode Comparator** — pick Mode A vs Mode B and a chorale, generate both, see **Divergent Beats** and a per-beat **Chord Diff**.

### 3.6 Keyboard shortcuts
`Space` play/pause · `←` / `→` previous / next beat (canvas open) · `[` / `]` previous / next flagged beat (uploaded score).

---

### 3.7 Bach Benchmarks and Generation parameters (explained)

**Bach Benchmarks (sidebar).** Five real Bach chorales from the `music21` corpus, held out from training so the test is fair:
Nun sich der Tag geendet hat · Weg, mein Herz, mit den Gedanken · Allein Gott in der Höh' sei Ehr' · Was betrübst du dich, mein Herze · Es wird schier der letzte Tag herkommen.
Clicking one generates a harmonization right away with the selected mode (CASCADe by default) and opens the canvas. The highlighted entry is the chorale currently loaded. Use them as the known passages to compare against the human reference (Bach 6.62%).

**Generation parameters (Parameters button in the prompt box).** Settings apply to the *next* generation.

| Slider | Default | Meaning |
|---|---|---|
| **Caution limit** (tau, 65%) | 0.6455 | Uncertainty level where the solver starts tightening style rules. Strictness = `min + (1-min) x sigmoid(k x (uncertainty - tau))`. Lower = stricter, stiffer, safer. Higher = more freedom, more liberties and rule slips. Calibrated to land near Bach's 6.62%. CASCADe mode only. |
| **Penalty strength** | 0.12 | Multiplier on the cost of breaking a soft rule: `cost = penalty_weight x sum(rule weight x strictness)`. Higher = solver avoids parallels and big leaps even if chords are less probable to the model. Lower = trusts the model more. Also feeds the cost in Strict, Fixed Soft and Scheduled. |

Demo idea: generate with defaults, then drag Caution limit to ~30% and regenerate (rules clamp down), then ~90% (rules loosen). Watch the amber Rule Strictness line and Style Liberties in the DP Solver tab. Try this beforehand; exact effect sizes were not measured.

---

## 4. Recommended demo script (~10 minutes)

**Act 1 — The idea (1 min).** Home screen. Give the pitch. Point at the mode selector and say the five modes.

**Act 2 — Generate (2 min).**
1. Sidebar → **Bach Benchmarks** → click the first chorale.
2. Canvas opens. Show the **piano roll**, then the **uncertainty chart**: "Blue is how unsure the AI is; amber is how strict the rules are. Notice they move together."
3. Press **Play** (or Space).
4. Switch to **DP Solver & Guardrails**: show the beam graph (blue path, red pruned), "Core Safety Rules — always locked", "Style Liberties under 6.6%".

**Act 3 — Compare (2 min).**
1. Close Canvas → type *Compare Strict vs CASCADe audio differences* → Send → reply **Yes**.
2. In the canvas, toggle **Strict | CASCADe** in the Playback section and play both. "Strict sounds stiffer; CASCADe takes small liberties only where it's confident."
3. Use jump-to-difference to land on a beat where they differ.

**Act 4 — Your own score: audit, repair, coach (3–4 min).**
1. **+** → *Upload files* → choose a MIDI/MusicXML.
2. **Audit Notes**: read counts, open a **Needs attention** card → **Hear Loop** / **Magnify Defect** (original then repaired) → **Apply Fix**.
3. Switch to **Harmony Coach**: click *Why this note change?*, then *Show 3 harmonic alternatives* → **Preview** → **Apply**. Try "Keep original Soprano & re-voice inner parts".
4. Toolbar: switch **Ensemble** to *String Quartet* (watch the Viola alto clef), **Score Layout** to *Open Score*. Turn **Diagnostics On** to show the numbers behind it.
5. Use `[` / `]` to hop between flagged beats.

**Act 5 — Evidence (1–2 min).** Sidebar → **Ablation Lab**: 5-mode table, Pareto star, uncertainty validation, then Mode Comparator.

---

## 5. Likely questions & where to point

| Question | Answer / where to navigate |
|---|---|
| What's the novelty? | Rule strictness adapts per beat to model uncertainty: `scale = min + (1-min)·sigmoid(k·(u − τ))`. Show the uncertainty chart. |
| What are hard vs soft rules? | Hard (never broken): voice range, voice crossing, chord membership. Soft (weighted): parallel 5ths/8ves, exposed 5ths/8ves, leap limit, dissonance resolution, upper-voice spacing. → *DP Solver & Guardrails* tab. |
| How is uncertainty measured? | Output entropy, top-2 margin, attention entropy, MC-dropout variance. The default signal is **top-2 margin** (best AUROC). → Ablation Lab → *Uncertainty Metric Validation*. |
| What's τ / "Caution limit"? | The uncertainty threshold where rules start tightening (default 0.6455, calibrated). → Composer → **Parameters**. |
| Why 6.62%? | Real Bach chorales (100) break soft rules 6.62% of the time; we aim to be close to human, not zero. |
| How does the decoder pick chords? | Beam-search DP minimising `model NLL + rule_scale × rule_cost`. → *Viterbi Beam-Search Graph*. |
| How do you know it's better? | 50-chorale ablation + Pareto frontier. → **Ablation Lab**. |
| Does the coach hallucinate notes? | No. The Viterbi solver and music21 produce every pitch/fact; the chat only narrates. If Ollama is used to rephrase, replies inventing notes are discarded. Works fully offline. |
| Can it break hard rules when I pin notes? | No. Pins, voice locks and rule overrides re-solve live and never break range/crossing; undoable. |
| What is "Fidelity to original"? | γ (gamma): how strongly repairs are anchored to the uploaded notes. Higher = fewer changes. |
| What's the taste profile? | Learns from your accept/keep/pick/pin choices (local `backend/data/preferences.db`). It ranks suggestions only — never changes the model or the hard rules. |
| What file types can I upload? | MIDI and MusicXML in the UI. PDF/image (OMR via `homr`) exists in the API (`/upload-pdf`) but is future scope in the UI. |
| Model / stack? | Causal Transformer (`SATBTransformer`, PyTorch) · FastAPI backend · React + Vite frontend · Tone.js audio · music21 for corpus/analysis. |
| Where is the API? | http://127.0.0.1:8000/docs — `/generate`, `/compare`, `/ask`, `/benchmarks`, `/upload-score`, `/audit-repair`, `/export-score`, `/chat/musical`, … |

---

## 6. Code map (if someone asks "where is X in the code?")

| Feature | File |
|---|---|
| All UI state & routing (views, sessions, prompts) | `frontend/src/App.jsx` |
| Sidebar | `frontend/src/components/Sidebar.jsx` |
| Canvas / Studio | `frontend/src/components/CanvasDrawer.jsx` |
| Harmony Coach UI | `frontend/src/components/HarmonyCoach.jsx` |
| Ablation Lab | `frontend/src/components/AblationLab.jsx` |
| API client (+ offline demo data) | `frontend/src/api/cascadeApi.js` |
| Audio | `frontend/src/audio/satbPlayer.js` |
| REST endpoints | `backend/api/main.py`, `backend/api/studio.py` |
| Transformer & uncertainty | `backend/core/model/music_model.py`, `uncertainty.py` |
| Rules & per-mode scaling | `backend/core/rules/` (`evaluator.py`) |
| DP decoder / repair / alternatives | `backend/core/solver/dp_decoder.py`, `repair_decoder.py`, `alternatives.py`, `constraints.py` |
| Harmony coach logic | `backend/core/chat/harmony_coach.py` |
| Musical explanations | `backend/core/analysis/musicology_explainer.py` |
| Notation / clefs | `backend/core/data/notation.py` |
| Experiments | `backend/experiments/run_ablation.py`, `validate_uncertainty.py`, `evaluate_accuracy.py` |

---

## 7. Known issues to avoid during the demo

- Questions about a generated Bach run (e.g. "Where was the AI least sure?") answer and highlight the relevant beat; they need a run to exist first.
- **Demo Mode**: if the sidebar shows *API Status: Demo Mode*, the backend is down and you're seeing canned data.
- Generate/Compare from the chat need a **"Yes"** reply; sidebar preset clicks don't.
- Changing the mode while a confirmation is pending cancels it.
- The mode selector resets to **CASCADe** after each preset generation.
