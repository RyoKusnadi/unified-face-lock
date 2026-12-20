# Unified lock design check (local, tuning faces only) - Dec 20, 2026

Nothing pushed to Kaggle. No paper files edited.

## Design
Protected master = V5 cloak applied ON TOP of the identity-locked face (blend 1.0, keyed synthetic donor).
This is exactly the dec17b C1 master (run17b.locked_master, cloak=True), which already passed H4-H7, H9-H11.
New part: the platform also runs the dec19c two-sided spectral check on this master, using the cloak pattern d
computed on the locked image (the platform stores the key + gain grid, as before).
Authorized unlock = remove cloak with the key, add the sealed exact residual, then add the luminance unlock tag
(so the unlocked copy passes the platform check through the tag branch).

## Local tuning check (16 tuning faces: 12 SFHQ + 4 FFHQ, key 0; combo_tune.py)
- Benign false flags, dec19c locked rule: 0/384 (cloaked + unlocked, 6 standard + 6 social transforms). Clean (never protected) copies flagged 192/192.
- Freshly tuned rule on these combined images: tau1 0.902, tau2 0.371, taut 0.640, taub 0.869, tau1_hi 1.093, tau2_hi 1.225; also 0/384 flags, but A3 unflagged 12/16 vs 11/16 -> keep dec19c rule.
- Attacks flagged (dec19c rule): pur 16/16, blend0.25/0.5/0.75 16/16, keep1 16/16, keep12 16/16, boost0.5 16/16, boost_oracle0.5 16/16.
- A3 (dec19c attacker, not retrained): unflagged 11/16, change 4.6 grey levels, direct match to original 0/16 (VGGFace2 and ArcFace), max VGG sim 0.267.
- Every attack output, direct match to original: 0/16 on both recognizers. Served locked copies matched 0/16.
- Unlock: LPIPS box without tag 0.0018 (SFHQ) / 0.0010 (FFHQ); with tag 0.0225 mean, max 0.0426 (SFHQ), 0.0125 (FFHQ); similarity 0.998 / 0.992.
- Visibility: served face-box LPIPS 0.424 (SFHQ) / 0.442 (FFHQ), same as the identity lock alone.
- Not run locally: SD img2img edit test (needs GPU); dec17b H6 already showed 0% edit matches for this master.

Files: combo_tune.py, common20d.py, combo_tune_comb_sfhq12.json, combo_tune_comb_sfhq4_ffhq4.json
