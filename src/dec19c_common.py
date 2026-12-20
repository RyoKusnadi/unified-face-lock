"""Face sets for the Dec 19c follow-up confirmation of the two-sided platform-lock check.

Reuses every Dec 16, Dec 17 and Dec 17b set (dec17b_common.sets) and draws new ones that no earlier run has opened:
  tune      the Dec 17 tuning faces (sfhq_tune30 + ffhq_tune30): set the decision rule, as in dec17b
  confirmC  100 SFHQ + 100 FFHQ faces never used before: Random(1919) over the faces left after ALL earlier sets
            (Dec 16 pools incl. kill/edit/calib/new200/train/val, Dec 17 tune/confirm, dec17b confirmB, donors, groupB)
Disjointness from every earlier set is asserted in code.
"""
import os, random
import dec16_common as DC
import dec17_common as D17
import dec17b_common as DB

SEED = 1919


def sets(sfhq_root, ffhq_root, kill_path, dry=False):
    S = DB.sets(sfhq_root, ffhq_root, kill_path, dry)
    n_conf = 6 if dry else 100
    P = DC.pools(sfhq_root, kill_path, **(dict(n_new=10, n_train=40, n_val=4, n_edit=6, n_calib=20) if dry else {}))
    bn = lambda fs: {os.path.basename(f) for f in fs}
    s_used = {os.path.basename(f) for v in P.values() for f in v} | set(P["kill"])
    s_used |= bn(S["sfhq_tune"]) | bn(S["sfhq_confirm"]) | bn(S["sfhq_confirmB"]) | bn(S["donors"]) | bn(S["sfhq_groupB"])
    s_rest = [f for f in DC.sfhq_files(sfhq_root) if os.path.basename(f) not in s_used]
    f_used = bn(S["ffhq_tune"]) | bn(S["ffhq_confirm"]) | bn(S["ffhq_calib"]) | bn(S["ffhq_edit60"]) | bn(S["ffhq_confirmB"]) | bn(S["ffhq_groupB"])
    f_rest = [f for f in D17.all_files(ffhq_root) if os.path.basename(f) not in f_used]
    S["sfhq_confirmC"] = random.Random(SEED).sample(s_rest, n_conf)
    S["ffhq_confirmC"] = random.Random(SEED).sample(f_rest, n_conf)
    assert not (bn(S["sfhq_confirmC"]) & s_used), "SFHQ confirmC overlaps an earlier set"
    assert not (bn(S["ffhq_confirmC"]) & f_used), "FFHQ confirmC overlaps an earlier set"
    assert len(bn(S["sfhq_confirmC"])) == n_conf and len(bn(S["ffhq_confirmC"])) == n_conf
    S["_earlier_sfhq"] = sorted(s_used); S["_earlier_ffhq"] = sorted(f_used)
    return S
