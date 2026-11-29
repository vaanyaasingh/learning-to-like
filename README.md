# Learning to Like

Can a deep learning model learn one person's design taste from fewer than 16 choices, and does that make AI-generated design more diverse across people?

AI design tools generate interfaces for an average user who doesn't exist. Designers disagree on what looks good (Krippendorff's α = 0.25 across 20 designers), and the best current personalization method only moves from 0.610 to 0.620 pairwise accuracy after 8 choices.

This repo contains:

- **A few-shot taste model**: a meta-learned (Reptile) reward model on frozen vision encoders (SigLIP 2, DINOv2, UIClip) that adapts a 32-d taste vector to a new designer from 8–16 pairwise choices, trained with preference strength and written rationales.
- **A diversity study**: does ranking by each user's learned taste make the chosen designs more diverse across users (Vendi Score)?
- **Taste**: a local swipe-then-rerank web app backed by the trained model.

Spec and build guide: [`docs/PRD.md`](docs/PRD.md) · Progress: [`docs/BUILD_PLAN.md`](docs/BUILD_PLAN.md)

> **Status:** Phase 0 (scaffold). The setup and commands below are the target interface; they will work once the matching phase lands.

## Setup

```bash
# Python 3.11
pip install -e ".[dev]"
pre-commit install
cp .env.example .env    # GEMINI_API_KEY, ANTHROPIC_API_KEY, DATA_DIR
```

Data lives under `data/` (gitignored): `raw/`, `processed/`, `embeddings/`, `pools/`.

## Reproducing results

```bash
make check                                  # lint + tests (synthetic data, < 30 s per module)
make embed ENCODER=siglip2                  # cache embeddings once (GPU recommended)
python -m taste.train --config configs/m4_full.yaml
make eval CONFIG=m4_full                    # results/accuracy.csv + accuracy-vs-k plot
make ablations                              # full ablation table
make diversity                              # Vendi + quality table
make demo                                   # API + web app
```

Every number in `results/` is written by evaluation code from a config and a seed (0, 1, 2; reported as mean ± std).

## Results

_To be filled from `results/` once Phase 4 lands._

## References

See PRD §15.
