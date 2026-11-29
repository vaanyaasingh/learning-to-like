# Build plan

Eight phases, built in order (PRD §12). Each ends with a check Claude Code runs and shows before starting the next. **Phases 0–4 are the MVP.**

Tick boxes as work lands; move the "Current phase" line in `CLAUDE.md` only after the "Done when" check passes and is reviewed.

## Phase 0: scaffold

- [x] Create the repo layout from PRD §11, `pyproject.toml`, `Makefile`, `.env.example`
- [x] Add ruff, pytest, pre-commit; a CI-style `make check`
- [x] Synthetic dataset generator in `tests/fixtures.py`: 6 fake designers, 50 random embeddings, pairs labelled by a hidden per-designer linear taste

**Done when:** `make check` passes on an empty test suite and the synthetic generator runs.

## Phase 1: data

- [x] `taste/data/designpref.py`: adapter to the schema in PRD §6 (write against a sample of the real release; until access arrives, against the synthetic data)
- [x] `schema.py`: column definitions, `validate()`, strength → weight (split out of the adapter so the own-study importer can reuse it)
- [x] `splits.py`: designer-level 5-fold with validation designers
- [x] `episodes.py`: support/query sampling for any k
- [x] Tests: no designer appears in two splits of a fold; A/B flip keeps labels consistent; strength maps to weights

**Done when:** `python -m taste.data.summary` prints designers, pairs, strength histogram and rationale coverage.

## Phase 2: encoders and cache

- [ ] `encoders/base.py` interface: `encode(images) -> np.ndarray`; implementations for SigLIP 2, DINOv2, UIClip (verify each checkpoint id first)
- [ ] `cache.py`: batch-encode every screen, L2-normalise, write `data/embeddings/<encoder>.npy` + `index.parquet`; skip if cached
- [ ] Cache rationale embeddings the same way (all-MiniLM-L6-v2)

**Done when:** `make embed ENCODER=siglip2` finishes and a nearest-neighbour sanity check shows visually similar screens close together.

## Phase 3: baselines

- [ ] B0, B1, B2, B3 (PRD §7) in `models/baselines.py`
- [ ] `evaluate.py` with the full protocol from PRD §9 (folds × designers × k × draws), including the no-test-leak assertion

**Done when:** `make eval CONFIG=b1_global` writes `results/accuracy.csv`; on synthetic data B2 beats B1 at k = 16 (the hidden tastes differ).

## Phase 4: taste model and meta-learning

- [ ] `models/heads.py`, `taste_model.py`, `losses.py`, `adapt.py` per PRD §7–8
- [ ] Stage 1 (M1) and Reptile (M2) in `train.py`
- [ ] Unit tests: adaptation with φ fixed lowers support loss; on synthetic data M2 recovers the hidden taste better than M1 at k = 4

**Done when:** accuracy-vs-k plot for B0–B3, M1, M2 on real data (or synthetic, if data is still pending) is in `results/`.

---

*MVP ends here.*

## Phase 5: extra signals and ablations

- [ ] Strength weighting (M3), rationale loss (M4)
- [ ] Encoder and head ablations, taste size sweep (m = 8, 16, 32, 64)
- [ ] Significance tests (Wilcoxon, M4 vs. each baseline at k = 8); final results table

**Done when:** `make ablations` reproduces the full ablation table in PRD §9 from configs alone.

## Phase 6: generated pools and diversity

- [ ] `generate/prompts.py` (50 Screen2Words descriptions)
- [ ] `generate/llm_ui.py` (single-file HTML + Tailwind per candidate, 6 per model: Gemini, Claude)
- [ ] `generate/render.py` (Playwright, 390 × 844, full-page PNG)
- [ ] Filter broken renders (blank or error pages); log the count
- [ ] `diversity.py` per PRD §9, Experiment 3

**Done when:** `make diversity` writes the Vendi + quality table and a grid image of picks for 3 prompts.

## Phase 7: Taste demo

- [ ] `api/` per PRD §10, reusing `taste/adapt.py`; tests for every endpoint
- [ ] `web/` screens per PRD §10 (Start, Swipe, Gallery, Compare)
- [ ] `make demo` starts both

**Done when:** a fresh session can swipe 8 pairs and see the gallery reorder, and Compare shows two different top 6s.

## Phase 8 (stretch)

- [ ] MAML (second-order) vs. Reptile
- [ ] Active pair selection
- [ ] Own designer study importer (Go Girl, GDG RVCE)
- [ ] Poster transfer test
