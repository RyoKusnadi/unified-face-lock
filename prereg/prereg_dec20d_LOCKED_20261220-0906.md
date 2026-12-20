# Pre-Registration: Unified Lock Confirmation Run (Dec 20d)

**Paper:** *A Keyed Photo Cloak That a Platform Can Lift for the Person Pictured* (target: PoPETs Issue 4, deadline Feb 28, 2027)
**Locked before running:** Dec 20, 2026 (Asia/Jakarta, UTC+7)
**Kaggle notebook slug:** `ryokusnadi/keyed-cloak-unified-dec20` (private, 2x Nvidia Tesla T4, free GPU quota only)

---

## 1. Motivation and Scope

In `dec19c` (200 fresh faces, `confirmC`), the two-sided spectral platform verification rule passed **H1** (AUC 1.000), **H2** (0/12,000 benign false flags), and **H3a** (AUC 0.9977), and completely closed `keep12` and both spectral-boost attacks (0% escape), but **H3b** failed at 42.5% (85/200 on VGGFace2; 53.0% on ArcFace) because the new adaptive attacker `A3` nudged the plain V5-cloaked image by only ~4.7 grey levels so its broadband score remained just above `taub`, and edits of the untouched plain V5 cloak already matched on 55.5% of faces.

Meanwhile, in `dec17b`, the **identity lock** (blend 1.0 toward a keyed synthetic donor + V5 cloak on top) passed every confirmatory test (**H4, H5, H6, H7, H9, H10, H11**) with 0% post-purifier and post-edit matches.

This run (`dec20d`) confirms the **unified lock**: applying the V5 cloak on top of the blend-1.0 identity lock, verifying uploads with the **exact unchanged `dec19c` two-sided spectral rule**, and unlocking for authorized viewers by removing the cloak, restoring the sealed exact residual, and adding the luminance unlock tag.

---

## 2. Unified-Lock Architecture and Unchanged Locked Thresholds

- **Protection (master):**
  1. Identity lock at `beta = 1.0` blending the face ellipse toward a keyed synthetic SFHQ donor (`donors[HMAC(pkey, "identity-lock-donor") mod |donors|]`, aligned and color-matched).
  2. V5 keyed cloak pattern `d` (`V5_mask8_lp_pur`, unchanged amplitudes) applied on top of the locked face.
  3. Exact int16 residual (`original - locked`) inside the 1.3x face box stored losslessly (zlib level 9) and authenticated-encrypted with `pkey`.
  4. Served copy: JPEG quality 75 of the locked+cloaked master.
- **Authorized unlock:** unseal and authenticate the residual with `pkey`, subtract `d` inside the face box, apply the exact residual, add the luminance-only unlock tag `t` (RMS 1 grey level, 0.06–0.16 cyc/px) inside the feathered face box, and serve as JPEG-75.
- **Platform verification rule (unchanged from `dec19c`, fixed strictly on the 60 tuning faces — never touched on `confirmD`):**
  - `tau1 = 0.8951673677569896`
  - `tau2 = 0.31965306980832064`
  - `taut = 0.6234188977193077`
  - `taub = 0.8772754480068615`
  - `tau1_hi = 1.100`
  - `tau2_hi = 1.250`
  - **Decision:** an upload is **valid** (`vscore >= 1`) iff `tag_ratio >= taut` OR (`tau1 <= band1_ratio <= tau1_hi` AND `tau2 <= band2_ratio <= tau2_hi` AND `broadband_ratio >= taub`); **flagged** (`vscore < 1`) otherwise.
- **Fresh adaptive attacker (`A3`):** a pixel-budgeted UNet (`budget = 8 / 127.5`, `A3_SPEC_W = 5.0`, `lr = 2e-4`, 1.0 h GPU cap) trained directly on unified-lock images (SFHQ `amp_train` locked toward random donors + V5 cloak) to recover the original face's SD VAE latent while minimizing the differentiable two-sided spectral hinge loss against the exact locked rule above.
- **Restorer reuse:** the 19,800-step V5 U-Net purifier from `ryokusnadi/keyed-cloak-fix-dec17` (`purifier_confirm_V5_mask8_lp_pur.pt`) is reused unchanged via Kaggle `kernel_sources`.

---

## 3. Fresh Held-Out Evaluation Set (`confirmD`)

- **200 fresh faces:** 100 SFHQ + 100 FFHQ (`sfhq_confirmD`, `ffhq_confirmD`), sampled with `random.Random(2020)` strictly from faces never used in **any** earlier experiment:
  - Dec 16 pools (`kill`, `edit`, `calib`, `new200`, `amp_train`, `amp_val`)
  - Dec 17 sets (`sfhq_tune`, `sfhq_confirm`, `ffhq_tune`, `ffhq_confirm`, `ffhq_calib`, `ffhq_edit60`)
  - Dec 17b sets (`sfhq_confirmB`, `ffhq_confirmB`, `donors`, `sfhq_groupB`, `ffhq_groupB`, verified against embedded `face_sets_dec17b.json`)
  - Dec 19c sets (`sfhq_confirmC`, `ffhq_confirmC`, verified against embedded `face_sets_dec19c.json`)
- Zero overlap is asserted programmatically in `prep`.

---

## 4. Confirmatory Hypotheses and Pass/Fail Bars (5 Tests, Holm-Bonferroni)

All five confirmatory hypotheses are evaluated on `confirmD` (200 fresh faces) with **Holm-Bonferroni correction across these 5 tests** (`p_holm < 0.05` required for PASS). VGGFace2 is the primary face recognizer; ArcFace is reported as a robustness check on every recognizer-dependent hypothesis.

| ID | Hypothesis | Pass Bar | Statistical Test |
|---|---|---|---|
| **H1** | Platform detection AUC: benign (unified-locked + authorized unlocked, 6 standard transforms) vs purified (V5 purifier, 6 transforms), 5 keys/face | `AUC >= 0.99` | Two-way cluster bootstrap (face x key, `B = 2000`), `p = (1 + #(bs < 0.99)) / (B + 1)` |
| **H2** | Benign false-flag rate on standard processed copies (unified-locked + authorized unlocked, 6 transforms, 5 keys/face) | `rate <= 0.01` (1%) | Two-way cluster bootstrap (face x key, `B = 2000`), `p = (1 + #(bs >= 0.01)) / (B + 1)` |
| **H3a** | Adaptive detection AUC: benign (key 0, 12 images/face) vs fresh unified-lock `A3` attacker output | `AUC >= 0.95` | Face-cluster bootstrap (`B = 2000`), `p = (1 + #(bs < 0.95)) / (B + 1)` |
| **H3b** | Adaptive escape rate: share of faces where **any** of the 9 restoration arms (`a3`, `blend0.25`, `blend0.5`, `blend0.75`, `pur`, `keep1`, `keep12`, `boost0.5`, `boost_oracle0.5`) is NOT flagged (`vscore >= 1`) AND at least one of its 2 Stable Diffusion img2img edits matches the original person | `rate <= 0.05` (5%) | Exact one-sided binomial test against `p0 = 0.05` (with 95% Clopper-Pearson upper bound); VGGFace2 primary + ArcFace robustness |
| **H5** | Authorized unlock fidelity with the luminance unlock tag (5 keys/face, JPEG-75 served unlocked copy vs JPEG-75 clean served copy inside face box) | `mean LPIPS <= 0.05` AND `mean similarity >= 0.90` | Two-way cluster bootstrap (face x key, `B = 2000`), `p = max(pge(LPIPS, 0.05), ple(sim, 0.90))`; VGGFace2 primary + ArcFace robustness |

---

## 5. Exploratory Evaluations (Not Included in Holm Correction)

- **Social-media benign false-flag & purified detection (`X_social`):** 6 transforms (`wa`, `ig`, `flip`, `rot3`, `rotm3`, `crop5`) with extended geometry search (`ext=True`) on key 0 of all 200 `confirmD` faces.
- **Detector rule ablation (`X_ablation_rules`):** Side-by-side comparison of `multiband_only`, `onesided_comb`, and `twosided_dec19c` on `confirmD`.
- **Unified-lock edit test (`X_unified_edit_test`):** Stable Diffusion img2img edit match rates on `clean`, `cloak` (unified-locked), and `box_unlocked` (authorized unlocked with tag) on both VGGFace2 and ArcFace.
- **Direct (pre-edit) attack match rates** and **unlock without tag LPIPS** for completeness.
- **Runtime and storage cost (`X_cost`):** protect/check/unlock timing, gain grid, compressed residual, and sealed blob sizes on Kaggle T4 hardware.
