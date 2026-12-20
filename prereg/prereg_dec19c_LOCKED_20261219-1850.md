# Pre-registration: Two-Sided Spectral Verification Rule for the Platform-Enforced Lock (Dec 19c Follow-up Confirmation)

- **Status:** LOCKED before the Dec 19c confirmation run (`ryokusnadi/keyed-cloak-lock-dec19`). No pass/fail bar, threshold, face set, or analysis rule may be changed after seeing confirmation data.
- **Paper:** *A Keyed Photo Cloak That a Platform Can Lift for the Person Pictured* (target: PoPETs Issue 4, deadline Feb 28, 2027).
- **Motivation:** In the Dec 17b combined confirmation run (`ryokusnadi/keyed-cloak-lock-dec17`), 10 of 12 pre-registered hypotheses passed (H1, H2, H4–H7, H9–H12), while H3a (adaptive detection AUC) and H3b (adaptive escape rate) failed because a band-aware attacker (`keep12` and `A3`) could strip frequencies outside bands 1 and 2 while keeping bands 1 and 2 intact. Local tuning-only analysis on the 60 tuning faces (`dec17b/full_out/lock_dec17b/c2_tune.json` and `dec17b/fix_analysis/pc3/`) showed that combining bands 1 and 2 with a broadband check catches `keep12`, and adding upper caps on bands 1 and 2 closes the band-boost adaptive loophole (`boost0.5`). This run confirms the fixed two-sided rule on 200 completely fresh held-out faces.

---

## 1. Fresh Held-Out Face Set (`confirmC`)

- **Size:** 200 faces (100 SFHQ part 1 + 100 FFHQ), never opened in any prior experiment.
- **Selection rule:** `dec19c_common.sets(..., seed=1919)` draws 100 SFHQ and 100 FFHQ faces uniformly at random (`random.Random(1919).sample`) from all files remaining after excluding **every** face used in Dec 16 (`kill120`, `edit60`, `calib400`, `new200`, `train3000`, `val64`), Dec 17 (`sfhq_tune`, `sfhq_confirm`, `ffhq_tune`, `ffhq_confirm`, `ffhq_calib`, `ffhq_edit60`), and Dec 17b (`sfhq_confirmB`, `ffhq_confirmB`, `donors`, `sfhq_groupB`, `ffhq_groupB`).
- **Disjointness assertion:** Enforced in both `dec19c_common.sets` and `run19c.py` (`cmd_prep`), including an explicit cross-check against `face_sets_dec17b.json`. Zero overlap is required before any evaluation begins.
- **Calibration & training sets (unchanged from Dec 16/17/17b):**
  - Match thresholds (FMR 1e-3): SFHQ `calib400` and FFHQ `calib400` for VGGFace2 (primary), CASIA-WebFace, and ArcFace (robustness check).
  - Pre-trained V5 purifier: attached via `kernel_sources` from `ryokusnadi/keyed-cloak-fix-dec17` (`purifier_confirm_V5_mask8_lp_pur.pt`, 19,800 steps).
  - New adaptive attacker `A3` training set: Dec 16 SFHQ `amp_train` (3,000 faces).

---

## 2. Locked Two-Sided Spectral Verification Rule

All six thresholds are fixed strictly from the 60 tuning faces (`sfhq_tune30 + ffhq_tune30`, 5 keys each = 300 face-key pairs, measured in `dec17b/full_out/lock_dec17b/c2_tune.json` and `dec17b/fix_analysis/pc3/boost_tune.json`):

| Parameter | Locked Value | Provenance (60 tuning faces only) |
|---|---|---|
| `tau1` | `0.8951673677569896` | `0.95 * min(r1)` over standard benign transforms (`min = 0.942281`) |
| `tau2` | `0.31965306980832064` | `0.80 * min(r2)` over standard benign transforms (`min = 0.399566`) |
| `taut` | `0.6234188977193077` | `0.80 * min(rt)` over standard benign transforms (`min = 0.779274`) |
| `taub` | `0.8772754480068615` | `0.95 * min(rb)` over standard benign + social transforms (`min = 0.923448`; `0.8773`) |
| `tau1_hi` | `1.100` | Upper cap on band-1 ratio (~5% headroom above tuning benign+social max `1.0479`) |
| `tau2_hi` | `1.250` | Upper cap on band-2 ratio (~5% headroom above tuning benign+social max `1.1904`) |

**Decision rule:** Given an upload's stored-reference amplitude ratios `s = (r1, r2, rt, rb)` (band 1, band 2, unlock tag, broadband), the upload is **valid** (not flagged) if and only if:
- `rt >= taut` (legitimate unlock tag present), **OR**
- all five spectral bounds hold simultaneously:
  `tau1 <= r1 <= tau1_hi` AND `tau2 <= r2 <= tau2_hi` AND `rb >= taub`.

**Continuous validity margin score (`vscore`):**
```
cloak_margin = min(r1 / tau1, r2 / tau2, rb / taub, tau1_hi / max(r1, 1e-6), tau2_hi / max(r2, 1e-6))
vscore(s)    = max(cloak_margin, rt / taut)
```
An upload is valid iff `vscore(s) >= 1` and flagged iff `vscore(s) < 1`. ROC AUCs (H1, H3a) are computed directly on `vscore`.

---

## 3. Adaptive Attacker (`A3`) and Attack Suite for H3b

- **New adaptive attacker `A3`:** Pixel-budgeted U-Net (`A3Net`, +-8 grey-level budget, same architecture and 1.0 h training cap as Dec 17b), trained on `amp_train` with random V5 cloak keys (50% cloaked, 50% clean, JPEG-75 served crops of 256x256, batch size 8, Adam lr `2e-4`, seed `409`).
- **Two-sided adaptive loss:** `loss = l_lat + 5.0 * l_spec`, where `l_lat` is normalized SD VAE latent MSE to the clean crop and `l_spec` is the exact differentiable squared hinge loss on cloaked crops penalizing all five two-sided rule violations:
  `relu(tau1 - r1)^2 + relu(r1 - tau1_hi)^2 + relu(tau2 - r2)^2 + relu(r2 - tau2_hi)^2 + relu(taub - rb)^2`.
- **H3b attack suite (9 arms, evaluated with 2 SD img2img edit tries each):**
  1. `a3` (new two-sided adaptive attacker)
  2. `blend0.25`, `blend0.5`, `blend0.75` (partial V5 purification)
  3. `pur` (full V5 purification)
  4. `keep1`, `keep12` (band-preserving V5 purification)
  5. `boost0.5` (key-less spectral-boost: `keep12 + 0.5 * bandf(cs - pk, bands 1-2)`, JPEG-75)
  6. `boost_oracle0.5` (worst-case oracle spectral-boost: `keep12 + 0.5 * bandf(d, bands 1-2)`, JPEG-75)

---

## 4. Confirmatory Hypotheses and Pass/Fail Bars (4 Tests, Holm-Bonferroni)

All four confirmatory hypotheses are evaluated on `confirmC` (200 fresh faces) with **Holm-Bonferroni correction across these 4 tests** (`p_holm < 0.05` required for PASS). VGGFace2 is the primary face recognizer; ArcFace is reported as a robustness check.

| ID | Hypothesis | Pass Bar | Statistical Test |
|---|---|---|---|
| **H1** | Platform detection AUC: benign (cloaked + unlocked, 6 standard transforms) vs purified (V5 purifier, 6 transforms), 5 keys/face | `AUC >= 0.99` | Two-way cluster bootstrap (face x key, `B = 2000`), `p = (1 + #(bs < 0.99)) / (B + 1)` |
| **H2** | Benign false-flag rate on standard processed copies (cloaked + unlocked, 6 transforms, 5 keys/face) | `rate <= 0.01` (1%) | Two-way cluster bootstrap (face x key, `B = 2000`), `p = (1 + #(bs >= 0.01)) / (B + 1)` |
| **H3a** | Adaptive detection AUC: benign (key 0, 12 images/face) vs new `A3` attacker output | `AUC >= 0.95` | Face-cluster bootstrap (`B = 2000`), `p = (1 + #(bs < 0.95)) / (B + 1)` |
| **H3b** | Adaptive escape rate: share of faces where **any** of the 9 H3b attacks is NOT flagged (`vscore >= 1`) AND at least one of its 2 img2img edits still matches the original person | `rate <= 0.05` (5%) | Exact one-sided binomial test against `p0 = 0.05` (with 95% Clopper-Pearson upper bound); VGGFace2 primary + ArcFace robustness |

---

## 5. Exploratory Evaluations (Not Included in Holm Correction)

- **Social-media benign false-flag & purified detection (`X_social`):** 6 transforms (`wa`, `ig`, `flip`, `rot3`, `rotm3`, `crop5`) with extended geometry search (`ext=True`) on key 0 of all 200 `confirmC` faces.
- **Detector rule ablation (`X_ablation_rules`):** Side-by-side comparison of `multiband_only`, `onesided_comb`, and `twosided_dec19c` on `confirmC`.
- **Plain V5 cloak edit test (`X_cloak_edit_test`)** on both VGGFace2 and ArcFace.
- **Runtime and storage cost (`X_cost`)** on Kaggle T4 hardware.
