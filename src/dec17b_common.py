"""Face sets for the Dec 17b combined lock run (C2 platform lock + C1 identity lock).

Reuses every Dec 16 and Dec 17 set and draws new ones that no earlier run has opened:
  tune      the Dec 17 tuning faces (sfhq_tune30 + ffhq_tune30), already seen in the Dec 17 pilot  -> tuning only
  confirmB  100 SFHQ + 100 FFHQ faces never used before: Random(1817) over the faces left after ALL Dec 16 and
            Dec 17 sets (including the 200 Dec 17 confirmation faces, which stay out of this run)
  donors    300 SFHQ faces (synthetic people) for the identity lock: the next 300 of the same SFHQ draw
  groupB    120 SFHQ + 120 FFHQ more new faces for the composited group photos (H9, H10c): Random(1917) over the faces
            left after everything above
  train     the Dec 16 SFHQ training faces (train3000), for the attackers (purifier, A3, inverter)
  calib     the Dec 16 threshold faces (SFHQ calib400, FFHQ calib400), for match thresholds
"""
import os, random
import dec16_common as DC
import dec17_common as D17


def sets(sfhq_root, ffhq_root, kill_path, dry=False):
    S = D17.sets(sfhq_root, ffhq_root, kill_path, dry)
    kw = dict(n_new=10, n_train=40, n_val=4, n_edit=6, n_calib=20) if dry else {}
    n_conf, n_don = (6, 8) if dry else (100, 300)
    P = DC.pools(sfhq_root, kill_path, **kw)
    used = {os.path.basename(f) for v in P.values() for f in v} | set(P["kill"])
    used |= {os.path.basename(f) for k in ("sfhq_tune", "sfhq_confirm") for f in S[k]}
    rest = [f for f in DC.sfhq_files(sfhq_root) if os.path.basename(f) not in used]
    pick = random.Random(1817).sample(rest, n_conf + n_don)
    fused = {os.path.basename(f) for k in ("ffhq_tune", "ffhq_confirm", "ffhq_calib", "ffhq_edit60") for f in S[k]}
    frest = [f for f in D17.all_files(ffhq_root) if os.path.basename(f) not in fused]
    fpick = random.Random(1817).sample(frest, n_conf)
    S.update(sfhq_confirmB=pick[:n_conf], donors=pick[n_conf:], ffhq_confirmB=fpick)
    n_grp = 6 if dry else 120
    taken = {os.path.basename(f) for f in pick}
    S["sfhq_groupB"] = random.Random(1917).sample([f for f in rest if os.path.basename(f) not in taken], n_grp)
    ftaken = {os.path.basename(f) for f in fpick}
    S["ffhq_groupB"] = random.Random(1917).sample([f for f in frest if os.path.basename(f) not in ftaken], n_grp)
    names = lambda k: {os.path.basename(f) for f in S[k]}
    sf = ("sfhq_tune", "sfhq_confirm", "sfhq_calib", "amp_train", "amp_val", "sfhq_confirmB", "donors", "sfhq_groupB")
    for i, a in enumerate(sf):
        for b in sf[i + 1:]:
            assert not (names(a) & names(b)), (a, b)
    assert not ((names("sfhq_confirmB") | names("sfhq_groupB")) & (used | set(P["kill"])))
    ff = ("ffhq_tune", "ffhq_confirm", "ffhq_calib", "ffhq_edit60", "ffhq_confirmB", "ffhq_groupB")
    for i, a in enumerate(ff):
        for b in ff[i + 1:]:
            assert not (names(a) & names(b)), (a, b)
    return S
