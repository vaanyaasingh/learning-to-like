# Data notes

Log every way the real data differs from the normalised schema in PRD §6, and what the adapter (`taste/data/designpref.py`) does about it. Downstream code reads only the normalised tables; fixes go in the adapter, never downstream.

## DesignPref release

- **Access status:** confirming access with the authors (Peng, Bigham, Wu).
- **Format received:** _not yet_
- **Licence / redistribution of derived embeddings:** _unknown, see open questions_

## Adapter assumptions until the release arrives

`taste/data/designpref.py` is written against synthetic data. When the real release lands, adjust `RawFormat` (column map, choice encoding) first; change code only if that isn't enough.

- Input is two tables: screens (one row per screenshot) and judgments (one row per designer × pair). Raw column names map to schema names through `RawFormat`.
- Choice may be 0/1 or letters; `a`/`1` → A preferred, `b`/`0` → B, `tie`/`equal`/`none` → tie (dropped). Any other value is dropped and counted as `n_unknown_choice`.
- Rows are dropped, each counted once in this order: tie, unknown choice, self-pair, missing screen.
- No strength column → every judgment gets strength 4 (weight 1.0) and `has_strength=False`, so M3 equals M2.
- No rationale column → empty strings and `has_rationale=False`, so M4 can't be tested.
- No `pair_id` → derived as the sorted screen ids joined by `__`.
- A/B order is randomised (seeded) after cleaning; the preferred screen never changes.
- Episodes split support/query by `pair_id`, so a pair a designer judged twice can't leak between support and query.

## Schema deviations

| Field | Expected (PRD §6) | Actual in release | Adapter handling |
|---|---|---|---|
| | | | |

## Preprocessing log

Record counts each time the adapter runs on a new release.

| Date | Screens | Judgments | Designers | Ties dropped | Missing screens | Rationale coverage |
|---|---|---|---|---|---|---|
| | | | | | | |

## Generated pools (Phase 6)

| Date | Prompts | Candidates generated | Broken renders filtered | Drop rate |
|---|---|---|---|---|
| | | | | |

## Open questions

- [ ] What exact format and licence does the DesignPref release use, and may we redistribute derived embeddings?
- [ ] Can we obtain the per-pair numbers behind the 0.610 → 0.620 result to reproduce B4 rather than cite it?
- [ ] Which UIClip checkpoint matches the paper, and is it on Hugging Face?
- [ ] How many demo users does the evaluation panel expect to try Taste live?
