# CLAUDE.md — Learning to Like

Few-shot **taste model**: a meta-learned reward model on frozen vision encoders that learns one designer's UI taste from 8–16 pairwise choices, plus **Taste**, a swipe-then-rerank demo app.

- Full spec: [`docs/PRD.md`](docs/PRD.md) (sections are referenced below as §N)
- Phase checklist and progress: [`docs/BUILD_PLAN.md`](docs/BUILD_PLAN.md)
- Dataset quirks and deviations: [`docs/data_notes.md`](docs/data_notes.md)

## Current phase

**Phase 2: encoders and cache.** Update this line when a phase's "Done when" check passes and is reviewed.

## Working rules (the contract for every session, PRD §13)

- **One phase at a time.** Work only on the current phase in `docs/BUILD_PLAN.md`. Finish with its "Done when" check, show the output, and stop for review before the next phase.
- **Plan first.** At the start of a phase, list the files you will create or change and the tests you will add, then build.
- **Tests before real data.** Every module gets a unit test that runs on the synthetic fixtures (`tests/fixtures.py`) in under 30 s. Never wait on DesignPref access to test logic.
- **No silent assumptions about the dataset.** If the real release differs from the schema in PRD §6, update the adapter (`taste/data/designpref.py`), not the downstream code, and note the difference in `docs/data_notes.md`.
- **Verify external ids.** Check every Hugging Face checkpoint, pip package and API model name exists before writing code against it. If one doesn't, stop and say so.
- **Never leak test designers.** Splits are by designer. Any code path that fits or tunes on a test designer's query pairs is a bug. Keep the assertion in `taste/evaluate.py`.
- **Config, not code, for experiments.** Every result in `results/` must be reproducible from a config file and a seed, with the config copied into the run folder.
- **Cache once.** Encoders run only in `make embed`. Training, evaluation and the API read cached `.npy` files.
- **Report honestly.** Write every number to CSV straight from evaluation code; never type results by hand. Report negative or null results as they are.
- **Keep secrets out.** API keys only in `.env` (gitignored); never print them in logs.
- **Small, typed, documented.** Type hints on every function, docstrings that state tensor shapes (e.g. `(batch, d)`), functions under about 50 lines.
- **Ask when blocked.** If a requirement conflicts with what the data or a library allows, stop and ask instead of choosing silently.

## Quick reference

**Model** (PRD §7): frozen encoder E → feature head φ (`LayerNorm(d) → Linear(d,256) → GELU → Dropout(0.1) → Linear(256,32)`) + bias head β (`Linear(256,1)`) → score

```
r(e, u) = φ(e)ᵀ u + β(e)        u ∈ R^32, initialised at learned u₀
P(A ≻ B | u) = σ(r(e_A, u) − r(e_B, u))
L = weighted BT + λ·L_aux + μ·‖u − u₀‖²     λ = 0.1, μ = 0.01 (tune on val designers)
```

**Adaptation** (shared by eval and demo, `taste/adapt.py`): copy u₀ → u, K = 10 SGD steps on support pairs, lr α = 0.1, update **u only**.

**Reptile outer loop** (PRD §8): 4 designers/step, k ∈ {2,4,8,16}, query ≤ 64 pairs, first-order grads into φ, β (AdamW lr 1e-4), `u₀ ← u₀ + 0.1·mean(u_adapted − u₀)`, 5k–20k steps, validate every 250 at k = 8.

**Evaluation** (PRD §9): designer-level 5-fold (4 test designers, 3 val), k ∈ {0,2,4,8,16}, 10 support draws per designer, seeds 0/1/2. Headline: pairwise accuracy at k = 8 vs. prior best **0.620**.

**Strength → weight:** 1→0.25, 2→0.5, 3→0.75, 4→1.0 (configurable).

## Commands (Makefile targets, to be built)

| Target | Does |
|---|---|
| `make check` | ruff + pytest |
| `make embed ENCODER=siglip2` | cache embeddings to `data/embeddings/<encoder>.npy` + `index.parquet` |
| `python -m taste.train --config configs/x.yaml` | train any variant |
| `make eval CONFIG=<name>` | write `results/accuracy.csv` + plot |
| `make ablations` | reproduce the full ablation table |
| `make diversity` | Vendi + quality table, grid image |
| `make demo` | start FastAPI + Next.js |

## Layout

```
taste/      data/ encoders/ models/ losses.py adapt.py train.py evaluate.py diversity.py generate/
configs/    base.yaml, b1–b3, m1–m4
api/        FastAPI (main.py, store.py, schemas.py), SQLite sessions
web/        Next.js App Router + Tailwind
data/       gitignored: raw/ processed/ embeddings/ pools/
results/    committed CSVs + plots
tests/      unit tests + synthetic fixtures
notebooks/  exploration only, never imported
```
