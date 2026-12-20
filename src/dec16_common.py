"""Shared face lists for the Dec 16 follow-up tests (SFHQ part 1).

Every set is drawn by a fixed rule, so each script finds exactly the same faces:
  kill120  the faces the original kill test used (kill_faces_used.txt)
  edit60   the 60 faces of the edit test and extra test   (edit_test.find_faces, Random(11))
  calib400 the 400 faces used to set the match thresholds (same call)
  new200   200 NEW faces for the repeat of the latent test (Random(16) over the rest)
  train    faces for training the adaptive purifier      (Random(4) over what is left)
  val      a few faces to watch the purifier's training (never used for a verdict)
No face is in two sets; check_disjoint() asserts it.
"""
import os, random
import edit_test as ET

EXT = (".png", ".jpg", ".jpeg", ".webp")


def sfhq_files(root):
    files = sorted(os.path.join(d, f) for d, _, fs in os.walk(root) for f in fs
                   if f.lower().endswith(EXT) and "segmentation" not in d.lower())
    return [f for f in files if "sfhq" in f.lower()]


def pools(root, kill_path, n_new=200, n_train=3000, n_val=64, n_edit=60, n_calib=400):
    kill = ET.load_kill_faces(kill_path)
    edit, calib, _ = ET.find_faces(root, n_edit, n_calib, kill)
    used = set(kill) | {os.path.basename(f) for f in edit + calib}
    rest = [f for f in sfhq_files(root) if os.path.basename(f) not in used]
    new200 = random.Random(16).sample(rest, n_new)
    used2 = used | {os.path.basename(f) for f in new200}
    rest2 = [f for f in rest if os.path.basename(f) not in used2]
    tr = random.Random(4).sample(rest2, min(len(rest2), n_train + n_val))
    P = dict(kill=sorted(kill), edit=edit, calib=calib, new200=new200, train=tr[:n_train], val=tr[n_train:])
    check_disjoint(P)
    return P


def check_disjoint(P):
    names = {k: {os.path.basename(f) for f in v} for k, v in P.items()}
    ks = list(names)
    for i, a in enumerate(ks):
        for b in ks[i + 1:]:
            both = names[a] & names[b]
            assert not both, f"face sets {a} and {b} overlap: {sorted(both)[:3]}"
