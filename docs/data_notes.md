# Data notes

Log every way the real data differs from the normalised schema in PRD §6, and what the adapter (`taste/data/designpref.py`) does about it. Downstream code reads only the normalised tables; fixes go in the adapter, never downstream.

## DesignPref release

- **Access status:** confirming access with the authors (Peng, Bigham, Wu).
- **Format received:** _not yet_
- **Licence / redistribution of derived embeddings:** _unknown, see open questions_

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
