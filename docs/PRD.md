# Learning to Like: PRD and Build Guide

Nov 29, 2026 · Vaanya Singh

> Source: Google Doc "Learning to Like PRD and Build Guide". §12 (build plan) lives in [`BUILD_PLAN.md`](BUILD_PLAN.md) and §13 (working rules) lives in [`../CLAUDE.md`](../CLAUDE.md), so each has one copy to keep up to date.

## 1. Overview

We will build a reward model that learns one designer's UI taste from 8 to 16 pairwise choices, plus a demo app called **Taste** that reranks AI-generated interfaces for each user. This document is both the product spec and the build guide Claude Code follows, phase by phase.

**Problem.** AI design tools generate interfaces for an average user who doesn't exist. Designers disagree on what looks good (Krippendorff's α = 0.25 across 20 designers), and the best current personalization method only moves from 0.610 to 0.620 pairwise accuracy after 8 choices.

**Research question.** Can a deep learning model learn one person's design taste from fewer than 16 choices, and does that make AI-generated design more diverse across people?

### Goals

- **G1 Few-shot taste model:** a meta-learned reward model on frozen vision encoders that adapts to a new designer from 8 to 16 pairs.
- **G2 Use discarded signals:** train with preference strength (confidence weights) and written rationales (auxiliary loss).
- **G3 Diversity test:** measure whether ranking by each user's learned taste makes the chosen designs more diverse across users (Vendi Score).
- **G4 Taste demo:** a swipe-then-rerank web app backed by the trained model.

### Non-goals

- Generating UIs with a fine-tuned generator. We only rank candidates that existing LLMs produce.
- Fine-tuning the vision backbone end to end.
- Production-grade auth, scaling or mobile apps.

### Success metrics

| Metric | Target | Measured on |
|---|---|---|
| Pairwise accuracy after 8 picks | Above 0.620 (prior best) | Held-out DesignPref designers |
| Accuracy vs. number of picks | Monotonic gain from 0 to 16 picks | Same, at 0, 2, 4, 8, 16 |
| Gain from strength + rationales | Positive in ablation, reported either way | Same |
| Cross-user diversity | Vendi Score of personalized picks vs. generic picks, reported either way | Generated candidate pools |
| Demo latency | Rerank under 2 s for 24 candidates | Local GPU or CPU |

## 2. Concepts primer

Every idea the model uses, in plain words, in the order you meet them in the pipeline.

| Concept | What it is | Where it shows up here |
|---|---|---|
| Embedding | A fixed-length vector that summarises an input, so similar inputs land close together | Each UI screenshot becomes a vector e (for example 768 numbers) |
| Contrastive pretraining | Training an encoder so matching image-text pairs score high and mismatched pairs low | Why SigLIP 2 and UIClip already "understand" screenshots |
| Self-supervised learning | Learning from the data itself with no human labels (e.g. DINOv2 matches views of the same image) | DINOv2 as a second, purely visual encoder |
| Transfer learning | Reusing a model trained on one task as the starting point for another | We freeze the encoder and train only a small head |
| Frozen backbone | Encoder weights are not updated; embeddings can be computed once and cached | Makes training cheap: one GPU is enough |
| Reward model | A network that outputs a score r(x) saying how good input x is for someone | The reward head scores each screenshot for a user |
| Pairwise preference | A label of the form "A was preferred to B", easier and more reliable than absolute ratings | All training data is A-vs-B choices |
| Bradley-Terry model | Probability A beats B = sigmoid(r(A) − r(B)); trained with binary cross-entropy | Our main loss, the same idea used for RLHF reward models |
| Latent user variable / taste vector | A small learned vector u describing one person; the reward is conditioned on it | r(e, u): same screenshot, different score per user |
| Few-shot learning | Adapting to a new task from very few labelled examples | 8 to 16 swipes from a new designer |
| Meta-learning | "Learning to learn": training across many tasks so adapting to a new one is fast | Each designer is one task |
| MAML | Meta-learns an initialisation that reaches good performance after a few gradient steps; needs second-order gradients (or a first-order approximation) | Option A for the outer loop |
| Reptile | First-order meta-learning: adapt on a task, then nudge the shared init toward the adapted weights | Option B, simpler and cheaper; our default |
| Inner / outer loop | Inner: adapt to one task's support set. Outer: update shared parameters using query-set loss | Inner adapts u; outer updates the head and the initial u |
| Support / query set | Within a task: support = examples used to adapt, query = held-out examples used to score that adaptation | Support = a designer's first k pairs, query = their remaining pairs |
| Confidence-weighted loss | Multiply each example's loss by a weight reflecting how sure the label is | DesignPref's 4-level preference strength |
| Auxiliary (multi-task) loss | An extra objective trained alongside the main one to shape the representation | Align u with embeddings of the designer's written rationales |
| Ablation | Remove one component and re-measure, to see what it contributes | No strength, no rationales, no meta-learning |
| Vendi Score | Diversity metric: the effective number of distinct items, from the eigenvalues of a similarity matrix | Diversity of designs picked across users |
| Pairwise accuracy | Share of held-out pairs where the model picks the same option the person did; 0.5 = chance | Headline metric |
| Krippendorff's α | Agreement between raters, 1 = perfect, 0 = chance level | Designers' α = 0.25 motivates personalization |

The two formulas to know:

$$
P(A \succ B \mid u) = \sigma\big(r_\theta(e_A, u) - r_\theta(e_B, u)\big)
$$

$$
\mathcal{L} = -\sum_i w_i \big[ y_i \log P_i + (1 - y_i) \log (1 - P_i) \big] + \lambda \, \mathcal{L}_{\text{aux}}
$$

Here $w_i$ is the confidence weight from preference strength, $y_i$ is 1 when A was chosen, and $\lambda$ sets how much the rationale loss counts.

## 3. Users and user stories

Three people use what we build: the researcher (Vaanya) running experiments, a demo user trying Taste, and the evaluator (guide and panel) checking results.

| As a | I want to | So that | Acceptance |
|---|---|---|---|
| Researcher | Run one command to cache embeddings for every screenshot | Training never re-encodes images | `make embed` writes one `.npy` per encoder plus an index |
| Researcher | Train any model variant from a config file | Ablations are a config change, not a code change | `python -m taste.train --config configs/x.yaml` runs end to end |
| Researcher | Get accuracy at 0, 2, 4, 8, 16 picks for every method in one table | I can compare against the 0.620 baseline | `make eval` writes `results/accuracy.csv` and a plot |
| Researcher | Measure cross-user diversity of picks | I can answer the second half of the research question | `make diversity` writes Vendi Scores per condition |
| Demo user | Swipe through 8 to 16 pairs of UIs | The app learns my taste | Picks are saved; taste vector updates after each swipe |
| Demo user | See a gallery of AI-generated UIs reranked for me | I can see the effect of my picks | Gallery reorders in under 2 s |
| Evaluator | See the model's top picks for two different users side by side | Personalization is visible | Compare view shows two users' top 6 |

## 4. Scope

The MVP is a trained few-shot model with a full evaluation; the demo and diversity study come next; anything beyond is stretch.

| Tier | Includes |
|---|---|
| MVP (must) | Data loading for DesignPref; cached embeddings from SigLIP 2; baselines (global reward model, per-user logistic regression); Bradley-Terry reward head with taste vector; Reptile meta-learning; accuracy-vs-picks evaluation on held-out designers |
| Core (should) | DINOv2 and UIClip encoders compared; confidence weighting; rationale auxiliary loss; full ablation table; generated candidate pools; Vendi diversity experiment; Taste demo (API + web UI) |
| Stretch (could) | MAML (second-order) vs. Reptile; own designer study with Go Girl and GDG RVCE; transfer test on social-media posters; active pair selection (pick the most informative next pair) |
| Out of scope | Training or fine-tuning a UI generator; end-to-end backbone fine-tuning; user accounts and auth beyond a local session id; deployment beyond a single machine |

## 5. System architecture

The system has three stages: encode every screenshot once, meta-train the heads once, then adapt only the small taste vector u for each user.

```
STAGE 1 · ENCODE ONCE                STAGE 2 · META-TRAIN ONCE              STAGE 3 · ADAPT PER USER
┌──────────────────────┐            ┌──────────────────────────┐          ┌───────────────────────────┐
│ UI screenshots       │            │ cached embeddings e      │          │ user's k picks (support)  │
│   ↓                  │            │   ↓                      │          │   ↓                       │
│ frozen encoder E     │──  .npy ──▶│ feature head φ, bias β   │── φ,β,u₀▶│ inner loop: fit u from u₀ │
│ (SigLIP 2 / DINOv2 / │            │ + initial taste u₀       │          │   ↓                       │
│  UIClip)             │            │ Reptile over designers   │          │ score r(e,u) = φ(e)ᵀu+β(e)│
│ rationales → MiniLM  │            │ (weighted BT + aux + reg)│          │ rank candidates           │
└──────────────────────┘            └──────────────────────────┘          └───────────────────────────┘
                                                                            used by evaluate.py and api/
```

*(Text reconstruction of the diagram in the source doc.)*

The encoder never trains, so the heavy step runs once and everything after it works on cached vectors. Evaluation and the demo share the same adapt-then-rank code (`taste/adapt.py`).

## 6. Data

All training uses DesignPref, normalised into one schema by an adapter, split by designer so test designers are never seen in training.

### Sources

| Source | Contents | Role | Status |
|---|---|---|---|
| DesignPref (Peng, Bigham, Wu) | About 12,000 pairwise judgments of AI-generated mobile UIs from 20 designers; multi-level preference strength; written rationales | Train, validate, test | Confirming access with the authors |
| Generated candidate pools | Fresh UIs from Gemini and Claude, prompts from Screen2Words descriptions, rendered with Playwright | Diversity experiment, demo gallery | We generate it (Phase 6) |
| Own designer study | About 10 designers from Go Girl and GDG RVCE × 150 pairs | Fallback training data, validation, poster transfer | Stretch |

### Normalised schema

The adapter in `taste/data/designpref.py` converts whatever format the release uses into these three tables (Parquet):

| Table | Columns |
|---|---|
| `screens` | `screen_id` (str), `image_path` (str), `prompt` (str, the UI description), `source` (designpref / generated / study) |
| `judgments` | `judgment_id`, `designer_id`, `pair_id`, `screen_a`, `screen_b`, `choice` (1 if A preferred), `strength` (int 1 to 4), `rationale` (str, may be empty), `timestamp` (optional) |
| `designers` | `designer_id`, `split` (train / val / test, per fold), `n_judgments` |

### Preprocessing

- Validate: every `screen_a` / `screen_b` exists in `screens`; drop ties if any and log the count.
- Randomise A/B order per judgment (flip `choice` accordingly) so the model can't learn a position bias.
- Map strength to a weight: 1 → 0.25, 2 → 0.5, 3 → 0.75, 4 → 1.0 (configurable).
- Render or resize screenshots to the encoder's input size; keep aspect ratio with padding (UIs are tall).
- Encode each screen once per encoder and cache embeddings (Phase 2).
- Embed rationales once with a sentence-embedding model and cache them.

### Splits

- Designer-level k-fold: 5 folds of 4 test designers; within the other 16, hold out 3 for validation. Report mean and standard deviation across folds.
- Within a test designer: sample a support set of k pairs (k = 0, 2, 4, 8, 16) for adaptation; score on all their remaining pairs (query). Repeat with 10 random support draws per designer.
- Seeds are fixed in config so every number is reproducible.

If the release format differs from this schema (for example no per-pair strength), the adapter fills what it can and the gap is recorded in [`data_notes.md`](data_notes.md).

## 7. Model specification

The default model is a frozen encoder, a small trainable feature head, and a per-user taste vector u that mixes those features into a score; adapting to a new user changes only u.

### Components

| Component | Spec | Trainable |
|---|---|---|
| Encoder E | SigLIP 2 vision tower (default), DINOv2-base, UIClip; image → embedding e of size d. Checkpoint ids live in config; Claude Code verifies each id on Hugging Face before use | No (frozen, cached) |
| Feature head φ | `LayerNorm(d) → Linear(d, 256) → GELU → Dropout(0.1) → Linear(256, m)`, m = 32 reward features | Yes (outer loop) |
| Bias head β | `Linear(256, 1)` on the hidden layer: a shared, user-independent quality score | Yes (outer loop) |
| Taste vector u | Vector of size m = 32; each user starts at a learned initial vector u₀ | u₀ in outer loop; u in inner loop |
| Rationale projector P | `Linear(m, t)` mapping u into the sentence-embedding space (t = 384 for all-MiniLM-L6-v2) | Yes, only when the aux loss is on |

### Scoring

$$
r(e, u) = \phi(e)^\top u + \beta(e)
$$

This follows the reward-features idea: φ learns shared taste dimensions (density, colour warmth, decoration and so on, discovered not hand-labelled), and u says how much this person cares about each. With φ fixed, fitting u is a convex logistic regression, so adaptation is stable even from 8 pairs.

Variant (config `head: mlp`): r = MLP([h; u]) with h the 256-d hidden layer. More expressive, less stable; used only as an ablation.

### Losses

- **Weighted Bradley-Terry (main).** For each pair, P = sigmoid(r(e_A, u) − r(e_B, u)); binary cross-entropy weighted by w from preference strength (w = 1 when strength is off).
- **Rationale alignment (auxiliary).** For a designer, t̄ = mean sentence embedding of the rationales in their support set. L_aux = 1 − cosine(P u, t̄). Skipped when the support set has no rationales.
- **Taste regulariser.** μ · ‖u − u₀‖², so u doesn't run far from the prior on 2 to 4 pairs.

Total loss = BT + λ · L_aux + μ · reg, with λ = 0.1 and μ = 0.01 as starting values (tuned on validation designers).

### Baselines and variants to implement

| Id | Name | What it is |
|---|---|---|
| B0 | Chance | Always 0.5 |
| B1 | Global reward model | Same head, no u: one model for everyone (the "average user") |
| B2 | Per-user logistic regression | Fit a linear scorer on frozen embeddings from the support set only |
| B3 | Prior-user weighting | Score each training designer's model on the support pairs, average their predictions weighted by that agreement (close to the Peng et al. idea) |
| B4 | Reported prior best | 0.620 at 8 picks, cited from Peng et al. 2026, not reimplemented |
| M1 | Taste vector, no meta-learning | Train φ, β and one u per training designer jointly; at test time fit u₀-initialised u on the support set |
| M2 | M1 + Reptile | Meta-learn φ, β, u₀ so that a few inner steps on u adapt well |
| M3 | M2 + strength weights | Weighted BT loss |
| M4 | M3 + rationale loss | Full model |

## 8. Training procedure

Training runs on cached embeddings, so each step is a few small matrix multiplies; meta-learning treats every training designer as a task and adapts only u in the inner loop.

### Stage 1: warm start (M1)

- Give every training designer their own u, initialised from u₀.
- Train φ, β, u₀ and all per-designer u jointly with the BT loss on all training judgments (AdamW, lr 1e-3, batch 512 pairs, up to 30 epochs, early stopping on validation-designer accuracy at k = 8).
- Save the checkpoint; M1 evaluation uses it directly.

### Stage 2: meta-learning with Reptile (M2 to M4)

Each outer step:

1. Sample a batch of 4 training designers (tasks).
2. For each designer, sample k from {2, 4, 8, 16} and split their pairs into a support set of k pairs and a query set of up to 64 other pairs.
3. Inner loop: copy u₀ to u; take K = 10 SGD steps on the support loss, updating u only (lr α = 0.1).
4. Compute the query loss with the adapted u. Backpropagate into φ, β (first-order; treat the adapted u as a constant).
5. Update u₀ Reptile-style: u₀ ← u₀ + ε · mean(u_adapted − u₀), ε = 0.1.
6. Update φ, β with AdamW on the averaged query loss (lr 1e-4).

Run 5,000 to 20,000 outer steps; validate every 250 steps on validation designers at k = 8 and keep the best checkpoint.

**MAML option (stretch):** keep the gradient through the inner loop (`torch.func` or `higher`), so the outer update also optimises how u adapts. Only worth it if Reptile plateaus.

### Stage 3: adaptation at test time and in the demo

- Start u at u₀ (k = 0 means the model falls back to the shared prior plus β).
- Run the same K inner steps on the user's support pairs. In the demo this runs after every swipe and takes milliseconds.
- Score candidates with r(e, u); rank descending.

### Defaults and logging

| Setting | Default |
|---|---|
| Seeds | 0, 1, 2 (report mean ± std) |
| Hardware | One GPU (Colab T4 or a GCP L4); CPU is enough once embeddings are cached |
| Tracking | CSV + TensorBoard by default; Weights & Biases optional via config |
| Checkpoints | `runs/<config-name>/<seed>/best.pt` with the config copied beside it |

## 9. Evaluation plan

The headline result is an accuracy-vs-picks curve on held-out designers for every baseline and variant; the second result is how much cross-user diversity personalization recovers without losing quality.

### Experiment 1: few-shot accuracy

- For each fold, each test designer, each k in {0, 2, 4, 8, 16}, each of 10 support draws: adapt, then score all query pairs.
- Metrics: pairwise accuracy (main), BT log-loss (secondary).
- Report: one plot, accuracy (y) vs. k (x), one line per method, with the 0.620 reference as a dashed line; one table with mean ± std at k = 8.
- Significance: Wilcoxon signed-rank test across test designers, M4 vs. each baseline at k = 8.

### Experiment 2: ablations

| Ablation | Compare | Question it answers |
|---|---|---|
| Encoder | SigLIP 2 vs. DINOv2 vs. UIClip vs. concatenation | Which representation carries taste best? |
| Meta-learning | M1 vs. M2 | Does learning to adapt beat plain multi-user training? |
| Strength | M2 vs. M3 | Do confidence weights help? |
| Rationales | M3 vs. M4 | Does aligning u with written reasons help, most at small k? |
| Head | linear-in-u vs. MLP | Is the simple head enough? |
| Taste size m | 8, 16, 32, 64 | How many taste dimensions are needed? |

### Experiment 3: personalization vs. homogenization

- **Pools:** 50 prompts from Screen2Words × 12 candidates each (6 Gemini, 6 Claude, varied temperature), rendered at a 390 × 844 mobile viewport.
- **Users:** every test designer, with u adapted from 8 of their pairs.
- **Conditions per prompt:** generic (B1's top pick, identical for everyone), personalized (each user's top pick under M4), random (a random candidate per user, the diversity ceiling).
- **Diversity:** Vendi Score of the set of users' picks per prompt, averaged over prompts. Compute similarity with a different encoder from the one that ranked (rank with SigLIP 2, measure with DINOv2) so the metric isn't circular.
- **Quality guard:** mean shared-quality score β and UIClip score of the picks per condition, so we can see if diversity costs quality.
- **Report:** a table of Vendi and quality per condition, and the share of the random-ceiling diversity that personalization recovers.

Generic picks have a Vendi Score of 1 by construction, so the interesting numbers are how close personalized gets to the random ceiling and whether quality holds. The result is reported whichever way it lands.

### Qualitative check

For 2 to 3 test designers with clearly different rationales, show their top 6 candidates side by side, with a few of their own rationale lines. This is also the evaluator's Compare view in the demo.

## 10. Taste demo app

Taste is a local web app: a FastAPI service holds the trained model and cached embeddings, and a Next.js front end shows pairs to swipe and a reranked gallery.

### Screens

- **Start:** short intro, "Start swiping" button; creates a session id (stored in the browser, no login).
- **Swipe:** two UI screenshots side by side (stacked on mobile); pick left or right, optional strength (slightly / clearly), optional one-line reason. A progress bar shows picks so far (target 8, max 16).
- **Gallery:** for a chosen prompt, all candidates ranked by the user's current u; top 3 highlighted; a toggle to show the generic ranking for comparison.
- **Compare (evaluator):** two sessions' top 6 side by side for the same prompt.

### Pair selection

- Default: random pairs from a curated set of 40 DesignPref screens that span styles.
- Stretch: active selection, picking the pair whose predicted outcome under the current u is closest to 50/50.

### API (FastAPI)

| Method | Path | Request | Response |
|---|---|---|---|
| POST | `/session` | none | `{session_id}` |
| GET | `/pair` | `session_id` | `{pair_id, a: {screen_id, image_url}, b: {...}}` |
| POST | `/pick` | `{session_id, pair_id, choice, strength?, reason?}` | `{n_picks, u_updated: true}` |
| GET | `/prompts` | none | `[{prompt_id, text, n_candidates}]` |
| GET | `/rank` | `session_id, prompt_id, mode=personal\|generic` | `[{screen_id, image_url, score}]` sorted |
| GET | `/compare` | `session_a, session_b, prompt_id` | `{a: [top 6], b: [top 6]}` |
| GET | `/health` | none | `{model, encoder, n_screens}` |

### Behaviour rules

- On every `/pick`, re-run inner-loop adaptation from u₀ on all of the session's picks (cheap; avoids drift).
- Sessions live in SQLite (`sessions`, `picks`); images are served from `/static/screens/`.
- `/rank` must answer in under 2 s for 24 candidates; it only needs a matrix multiply because embeddings are cached.
- No user data leaves the machine; reasons are stored locally for the aux loss experiments only with consent text shown on Start.

### Front end

Next.js (App Router) + Tailwind; keyboard shortcuts (← / →) on Swipe; images lazy-loaded; works at 390 px width.

## 11. Tech stack and repository

One Python package (`taste`) holds data, models, training and evaluation; the API and web app sit beside it in the same repo.

### Stack

| Layer | Choice |
|---|---|
| Language | Python 3.11 (ML, API), TypeScript (web) |
| ML | PyTorch 2.x, Hugging Face transformers, sentence-transformers (all-MiniLM-L6-v2 for rationales), scikit-learn, vendi-score |
| Config | YAML + pydantic models; one file per experiment |
| Data | pandas + Parquet; NumPy `.npy` for cached embeddings |
| Generation | Gemini and Claude APIs (keys in `.env`), Playwright (Chromium) for rendering |
| API | FastAPI + Uvicorn, SQLite for sessions |
| Web | Next.js (App Router), Tailwind |
| Quality | ruff, pytest, pre-commit; type hints everywhere |
| Compute | Colab T4 or a GCP L4 for encoding; CPU for everything after caching |

### Repository layout

```
learning-to-like/
├── README.md            # setup + how to reproduce every result
├── CLAUDE.md            # working rules (§13), for Claude Code
├── Makefile             # embed, train, eval, diversity, demo
├── pyproject.toml
├── .env.example         # GEMINI_API_KEY, ANTHROPIC_API_KEY, DATA_DIR
├── configs/
│   ├── base.yaml
│   ├── b1_global.yaml  b2_logreg.yaml  b3_prior_weight.yaml
│   └── m1_taste.yaml  m2_reptile.yaml  m3_strength.yaml  m4_full.yaml
├── data/                # gitignored: raw/, processed/, embeddings/, pools/
├── docs/                # PRD.md, BUILD_PLAN.md, data_notes.md
├── taste/
│   ├── config.py
│   ├── data/            # designpref.py (adapter), splits.py, episodes.py
│   ├── encoders/        # base.py, siglip2.py, dinov2.py, uiclip.py, cache.py
│   ├── models/          # heads.py, taste_model.py, baselines.py
│   ├── losses.py        # weighted BT, rationale alignment, regulariser
│   ├── adapt.py         # inner loop (shared by eval and demo)
│   ├── train.py         # stage 1 + Reptile / MAML
│   ├── evaluate.py      # accuracy vs k, ablations, significance
│   ├── diversity.py     # Vendi experiment
│   └── generate/        # prompts.py, llm_ui.py, render.py
├── api/                 # FastAPI app: main.py, store.py, schemas.py
├── web/                 # Next.js app
├── notebooks/           # exploration only, never imported
├── results/             # CSVs + plots committed for the report
└── tests/               # unit tests per module + a tiny synthetic dataset
```

## 12. Build plan for Claude Code

See [`BUILD_PLAN.md`](BUILD_PLAN.md): eight phases in order, each ending with a "Done when" check. Phases 0 to 4 are the MVP.

## 13. Working rules for Claude Code

See [`../CLAUDE.md`](../CLAUDE.md). It is the contract for every session.

## 14. Risks, fallbacks and open questions

The biggest risk is dataset access; everything else has a cheap fallback.

| Risk | Impact | Fallback |
|---|---|---|
| DesignPref access delayed or denied | No real training data | Build and test on synthetic data; run own study (about 10 designers × 150 pairs) with Go Girl and GDG RVCE |
| Release format lacks strength or rationales | M3 / M4 can't be tested | Report M1 and M2 only; collect strength and reasons in the own study |
| Only 20 designers: few meta-training tasks | Meta-learning overfits | Strong regulariser on u, small head, k-fold reporting; data-augment tasks by sub-sampling each designer's pairs |
| Frozen encoders miss layout details | Low ceiling on accuracy | Compare three encoders and their concatenation; add simple layout features (whitespace ratio, colour histogram) as a stretch |
| Generated UIs render broken | Smaller pools | Over-generate (12 per prompt), filter blank renders, report the drop rate |
| Personalized picks lose quality | Diversity looks good but picks are worse | Quality guard in Experiment 3; report the trade-off |

Open questions are tracked in [`data_notes.md`](data_notes.md#open-questions).

## 15. References

- Peng, Bigham and Wu, *Efficient Personalization of Generative User Interfaces*, 2026.
- Peng, Bigham and Wu, *DesignPref: Capturing Personal Preferences in Visual Design Generation*, 2025.
- Barreto et al., *Capturing Individual Human Preferences with Reward Features*, NeurIPS 2025.
- Poddar et al., *Personalizing RLHF with Variational Preference Learning*, NeurIPS 2024.
- Yun and Choo, *Scaling Up Personalized Image Aesthetic Assessment via Task Vector Customization*, ECCV 2024.
- Yang et al., *Personalized Image Aesthetic Assessment via Preference-rich Sample Mining and Cohort Merging (PRAC)*, 2026.
- Tschannen et al., *SigLIP 2*, 2025.
- Wu et al., *UIClip: A Data-driven Model for Assessing User Interface Design*, UIST 2024.
- Wu et al., *Improving User Interface Generation Models from Designer Feedback*, CHI 2026.
- Salehi et al., *ViPer: Visual Personalization of Generative Models via Individual Preference Learning*, ECCV 2024.
- *Co-Constructed or Constrained? How AI Collaboration Tools Reshape UI Design Practice*, CHI 2026.
- Friedman and Dieng, *The Vendi Score*, TMLR 2023.
- Oquab et al., *DINOv2*, 2023.
- Finn, Abbeel and Levine, *Model-Agnostic Meta-Learning*, ICML 2017.
- Nichol, Achiam and Schulman, *On First-Order Meta-Learning Algorithms (Reptile)*, 2018.
- Wang et al., *Screen2Words: Automatic Mobile UI Summarization*, UIST 2021.
