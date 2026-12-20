# Unified Face Lock: Reversible Protection Against AI Edits

Code, locked pre-registrations, Kaggle execution logs, and verification results for **Unified Face Lock: Reversible Protection Against AI Edits**.

## Overview

Unified Face Lock combines two layers on each face in a photo:

1. **Identity lock (blend 1.0)** — moves the public face away from the person's identity in face-recognition space while keeping an encrypted per-face residual (~1.03 MB median; zlib residual 366 KB) so key holders can restore the original face.
2. **V5 cloak pattern + two-sided spectral platform check + invisible luminance unlock tag** — lets a participating platform flag purified/unprotected faces while allowing clean locked faces and legitimately unlocked faces (with the unlock tag) to pass.

## Pre-Registered Confirmation Results (`dec20d`)

Evaluated on 200 fresh disjoint `confirmD` faces (100 SFHQ + 100 FFHQ; zero overlap with all 5,623 earlier faces), with Holm-Bonferroni correction across 5 pre-registered tests (VGGFace2 primary, ArcFace secondary confirmation). Full machine-readable verdict: [`results/dec20d/verdict_dec20d.json`](results/dec20d/verdict_dec20d.json).

| Test | Metric | Result | Holm p | Status |
|---|---|---|---|---|
| **H1** | Platform detection AUC (purified vs. clean) | **0.99999** [0.99992, 1.000] (5,999/6,000 flagged) | 0.0020 | PASS |
| **H2** | Benign false flags (locked + unlocked) | **0 / 12,000** (0.0%) | 0.0020 | PASS |
| **H3a** | Adaptive purifier AUC (score ranking) | **0.9913** [0.9873, 0.9947] | 0.0020 | PASS |
| **H3b** | Adaptive escape rate (unflagged AND identity match) | **0 / 200** (0.0%, 95% upper bound 1.49%; ArcFace **0 / 200**) | 0.00018 | PASS |
| **H5** | Keyed unlock quality (with unlock tag) | LPIPS **0.0146** [0.0137, 0.0156] (max 0.047, 0/1,000 > 0.05); sim **0.9941** VGGFace2 / **0.9841** ArcFace (1,000/1,000 matched) | 0.0020 | PASS |

- **Social media transforms (key 0, 6 transforms):** 0/1,200 false flags (locked and unlocked), 1,200/1,200 purified flagged.
- **T4 GPU timings:** protect 0.30 s, check 0.062 s (0.88 s extended), unlock 0.021 s per face.

### Honest Caveat & Trade-Offs

- **How A3 is stopped:** The fresh adaptive purifier (A3) stayed unflagged on **194/200 faces (97%)**, but its edits matched the original person on **0/200 faces** under both VGGFace2 and ArcFace because of the **identity lock** (compared to 180/200 VGGFace2 and 196/200 ArcFace for clean-face edits). All 8 other adaptive arms (`blend 0.25/0.5/0.75`, normal restoration, `keep1`, `keep12`, `boost0.5`, `boost_oracle0.5`) were **100% flagged** with **0 escapes**.
- **Visible public face:** The locked public face is visibly altered (LPIPS 0.420, 100% > 0.05) until unlocked with the key.
- **Deployment requirements:** Requires platform participation for the spectral check and ~1.03 MB median sealed blob storage per face.

## Experimental Progression

- **`results/dec17b/`** — Full suite (10/12 passing): group per-face unlock (LPIPS 0.00156, 0/160 other-face leak), wrong-key (0%), key-less inverter (0/200), 5 off-the-shelf cleaners (0/200), and edit models (InstructPix2Pix / inpainting / DDPM, 0%).
- **`results/dec19c/`** — Plain V5 platform-lock ablation (3/4 passing): failed H3b at 85/200 (**42.5% VGGFace2, 53.0% ArcFace**) against fresh A3, motivating the Unified Face Lock.
- **`results/dec20d/`** — Unified Face Lock confirmation (**5/5 passing**), including all 6 raw Kaggle execution logs in `results/dec20d/logs/` (`keyed-cloak-unified-dec20.log`, `prep.log`, `c2.log`, `a3.log`, `h3.log`, `verdict.log`). Note that the Kaggle CLI exports the source notebook (`notebooks/keyed-cloak-unified-dec20.ipynb`) separately from the raw execution logs.

## Repository Structure

```text
notebooks/   Kaggle runner notebook (keyed-cloak-unified-dec20.ipynb)
src/         Core Python implementation (15 scripts)
data/        Spectral amplitude profiles
prereg/      Locked pre-registration protocols and SHA-256 checksums
results/     Verdicts and logs for dec17b, dec19c, and dec20d
```

## Verify Locked Pre-Registration

```bash
cd prereg && sha256sum -c prereg_dec20d_LOCKED_20261220-0906.md.sha256
```

Expected SHA-256: `a17ac571b03a864ddd2d8612e30d5dfb17e6c9dbc7001a998cb1fe428a4e8c9c`

## License

Apache License 2.0 — see [`LICENSE`](LICENSE).
