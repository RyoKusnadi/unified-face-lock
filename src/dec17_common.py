"""Face sets for the Dec 17 cloak-fix pilot and confirmation.

Every set comes from a fixed rule, and no face is in two sets:
  from Dec 16 (dec16_common.pools on SFHQ part 1): kill120, edit60, calib400, new200, train3000, val64
  sfhq_tune30     30 SFHQ faces for tuning (pilot)        Random(1717) over the SFHQ faces left
  sfhq_confirm100 100 SFHQ faces for the confirmation     (the next 100 of the same draw)
  ffhq_edit60, ffhq_calib400  the FFHQ faces of the Dec 16 run (edit_test.find_faces, Random(11))
  ffhq_tune30, ffhq_confirm100  the same rule as SFHQ, over the FFHQ faces left
The confirmation faces are drawn now but never opened in the pilot.
"""
import os, random
import edit_test as ET
import dec16_common as DC

EXT = (".png", ".jpg", ".jpeg", ".webp")


def all_files(root):
    return sorted(os.path.join(d, f) for d, _, fs in os.walk(root) for f in fs if f.lower().endswith(EXT))


def sets(sfhq_root, ffhq_root, kill_path, dry=False):
    kw = dict(n_new=10, n_train=40, n_val=4, n_edit=6, n_calib=20) if dry else {}
    n_tune, n_conf = (4, 6) if dry else (30, 100)
    P = DC.pools(sfhq_root, kill_path, **kw)
    used = {os.path.basename(f) for k, v in P.items() for f in v} | set(P["kill"])
    rest = [f for f in DC.sfhq_files(sfhq_root) if os.path.basename(f) not in used]
    s = random.Random(1717).sample(rest, n_tune + n_conf)
    kill = ET.load_kill_faces(kill_path)
    fe, fc, _ = ET.find_faces(ffhq_root, kw.get("n_edit", 60), kw.get("n_calib", 400), kill)
    fused = {os.path.basename(f) for f in fe + fc}
    frest = [f for f in all_files(ffhq_root) if os.path.basename(f) not in fused]
    fsel = random.Random(1717).sample(frest, n_tune + n_conf)
    S = dict(sfhq_tune=s[:n_tune], sfhq_confirm=s[n_tune:], sfhq_calib=P["calib"], amp_train=P["train"], amp_val=P["val"],
             ffhq_tune=fsel[:n_tune], ffhq_confirm=fsel[n_tune:], ffhq_calib=fc, ffhq_edit60=fe)
    for a in ("sfhq_tune", "sfhq_confirm", "sfhq_calib", "amp_train", "amp_val"):
        for b in ("sfhq_tune", "sfhq_confirm", "sfhq_calib", "amp_train", "amp_val"):
            if a < b:
                assert not ({os.path.basename(f) for f in S[a]} & {os.path.basename(f) for f in S[b]}), (a, b)
    for a in ("ffhq_tune", "ffhq_confirm", "ffhq_calib", "ffhq_edit60"):
        for b in ("ffhq_tune", "ffhq_confirm", "ffhq_calib", "ffhq_edit60"):
            if a < b:
                assert not (set(S[a]) & set(S[b])), (a, b)
    return S
