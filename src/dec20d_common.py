"""Face sets for the Dec 20d unified-lock confirmation run.

Reuses every Dec 16, Dec 17, Dec 17b, and Dec 19c set (dec19c_common.sets) and ALSO explicitly excludes
every filename recorded in face_sets_dec17b.json and face_sets_dec19c.json before drawing 200 new held-out faces:
  confirmD  100 SFHQ + 100 FFHQ faces never used before: Random(2020) over the faces left after ALL earlier sets
            (Dec 16 pools incl. kill/edit/calib/new200/train/val, Dec 17 tune/confirm, dec17b confirmB/donors/groupB,
            and dec19c confirmC)
Disjointness from every earlier set is asserted in code.
"""
import json, os, random
import dec16_common as DC
import dec17_common as D17
import dec19c_common as D19

SEED = 2020


def _load_extra_exclusions():
    extra = set()
    here = os.path.dirname(os.path.abspath(__file__))
    for name in ("face_sets_dec17b.json", "face_sets_dec19c.json"):
        for base in (".", here):
            p = os.path.join(base, name)
            if os.path.exists(p):
                data = json.load(open(p))
                for v in data.values():
                    if isinstance(v, list):
                        extra.update(os.path.basename(fn) for fn in v)
                break
    return extra


def sets(sfhq_root, ffhq_root, kill_path, dry=False):
    S = D19.sets(sfhq_root, ffhq_root, kill_path, dry)
    n_conf = 6 if dry else 100
    bn = lambda fs: {os.path.basename(f) for f in fs}
    extra = set() if dry else _load_extra_exclusions()
    s_used = set(S["_earlier_sfhq"]) | bn(S["sfhq_confirmC"]) | extra
    f_used = set(S["_earlier_ffhq"]) | bn(S["ffhq_confirmC"]) | extra
    s_rest = [f for f in DC.sfhq_files(sfhq_root) if os.path.basename(f) not in s_used]
    f_rest = [f for f in D17.all_files(ffhq_root) if os.path.basename(f) not in f_used]
    S["sfhq_confirmD"] = random.Random(SEED).sample(s_rest, n_conf)
    S["ffhq_confirmD"] = random.Random(SEED).sample(f_rest, n_conf)
    assert not (bn(S["sfhq_confirmD"]) & s_used), "SFHQ confirmD overlaps an earlier set"
    assert not (bn(S["ffhq_confirmD"]) & f_used), "FFHQ confirmD overlaps an earlier set"
    assert len(bn(S["sfhq_confirmD"])) == n_conf and len(bn(S["ffhq_confirmD"])) == n_conf
    S["_earlier_sfhq"] = sorted(s_used)
    S["_earlier_ffhq"] = sorted(f_used)
    return S
