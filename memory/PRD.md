# BrailleEase – PRD

## Original problem statement
> https://github.com/Nitesh-thapliyal/BrailleEase.git — use this to build something where I can add Braille images and it translates to English text without hallucinations. Try not to plagiarize the code.

## Architecture
- **Frontend:** React 19 + Tailwind, single component `BrailleEase.js`, brutalist Swiss design system (Bricolage Grotesque + IBM Plex Sans, cobalt accent).
- **Backend:** FastAPI on port 8001 (supervisor), Python 3.11.
  - `braille_cv.py` — deterministic Grade-1 Braille pipeline using OpenCV (dot detection, bimodal pitch estimation, 2×3 cell decoding, number/capital indicators).
  - `server.py` — `POST /api/translate`, `GET /api/translations`, `DELETE /api/translations`.
- **AI verifier:** Gemini 3 Flash via `emergentintegrations` (`EMERGENT_LLM_KEY`). Strict prompt forbidding invention; outputs `NO_BRAILLE` if nothing is visible.
- **Storage:** MongoDB collection `translations` (id, text, cv_text, ai_text, confidence, source, dot_count, cell_count, created_at).

## Anti-hallucination strategy
1. CV pipeline runs first. If confidence ≥ 0.9 and no `?`, AI is skipped entirely.
2. Otherwise the AI verifier receives the image *and* the CV candidate. Prompt forbids invention and requires `?` for unclear cells.
3. Final selector trusts strong CV; if both agree → `hybrid`; if AI says `NO_BRAILLE` → empty result.

## User personas
- Sighted developers / educators learning Braille.
- Accessibility teams checking signage / printouts.
- Hobbyists reading occasional Braille snippets from photos.

## Core requirements (static)
- Image upload (PNG / JPEG / WEBP, ≤12 MB).
- Translate Grade 1 English Braille to English text deterministically when possible, with AI verification otherwise.
- Show confidence and source (CV / AI / Hybrid) transparently.
- Text-to-speech of the result via browser SpeechSynthesis.
- Copy translated text.
- Recent translations history with clear action.
- WCAG-AA contrast, visible focus rings, ARIA-live output region.

## What's been implemented — 2026-06-01
- ✅ Full neo-brutalist UI (header, hero, input/output bento, history, footer).
- ✅ Deterministic CV pipeline: dot detection → bimodal pitch estimation → 2×3 cell decoding → letters, digits (after `⠼`), capitals (after `⠠`), spaces.
- ✅ Gemini 3 Flash verifier with strict no-hallucination prompt.
- ✅ MongoDB-backed history (list / clear).
- ✅ Copy + browser TTS (start/stop).
- ✅ Drag-and-drop + file picker, error pill for unsupported types.
- ✅ Full test pass: 8/8 backend pytest, 10/10 frontend Playwright.

## Prioritized backlog
- **P1** Camera-capture input (mobile users).
- **P1** Per-cell overlay on preview image (show detected dots).
- **P2** Grade-2 contracted Braille support.
- **P2** Multi-line layout heuristics (currently best on single-line images).
- **P2** Downloadable transcript (.txt).
- **P3** PWA installability + offline CV-only mode.

## Future ideas
- Educational mode: tap a cell to see which dots are active and the rule used.
- Batch upload + ZIP export.
- API key / usage dashboard.
