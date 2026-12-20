"""Build the Dec 20d unified-lock confirmation notebook. Does NOT push.
usage: python build_nb_dec20d.py OUTDIR"""
import ast, hashlib, json, os, sys

D = "/workspace/paper/kaggle/dec20d"
OUT = sys.argv[1]
os.makedirs(OUT, exist_ok=True)

prereg_path = os.path.join(D, "prereg_dec20d.md")
prereg_text = open(prereg_path, "rb").read()
prereg_sha = hashlib.sha256(prereg_text).hexdigest()


def md(s):
    return {"cell_type": "markdown", "metadata": {}, "source": s}


def code(s):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s}


def wf(name, dest=None):
    return code("%%writefile " + (dest or name) + "\n" + open(os.path.join(D, name)).read())


hash_cell = "\n".join([
    "import hashlib, shutil",
    'shutil.copy("prereg_dec20d.md", W + "/prereg_dec20d.md")',
    'got = hashlib.sha256(open("prereg_dec20d.md", "rb").read()).hexdigest()',
    f'expected = "{prereg_sha}"',
    'open(W + "/prereg_sha256.txt", "w").write(got + "  prereg_dec20d.md\\n")',
    'print("prereg SHA-256:", got)',
    'assert got == expected, f"SHA-256 mismatch: {got} != {expected}"',
])

cells = [
    md(
        "# Keyed cloak: unified-lock confirmation run (Dec 20d)\n\n"
        "Confirmatory run testing the **unified lock** (blend-1.0 identity lock + V5 cloak + exact dec19c two-sided spectral verification rule + sealed residual & luminance unlock tag) on **200 fresh held-out faces** (confirmD: 100 SFHQ + 100 FFHQ, strictly disjoint from all Dec 16, Dec 17, Dec 17b, and Dec 19c sets).\n\n"
        f"- **Locked pre-registration:** prereg_dec20d.md (SHA-256: {prereg_sha})\n"
        "- **Confirmatory hypotheses (Holm-Bonferroni over 5 tests):** H1 (AUC >= 0.99), H2 (benign false-flag rate <= 1%), H3a (fresh unified-lock A3 detection AUC >= 0.95), H3b (unflagged-and-matching escape rate <= 5% across 9 arms including A3, keep12, boost0.5, boost_oracle0.5), H5 (authorized unlock with tag: mean LPIPS <= 0.05 and similarity >= 0.90, 5 keys/face; VGGFace2 primary + ArcFace robustness).\n"
        "- **Exploratory:** Social-media benign false flags & purified detection (X_social), detector rule ablation (X_ablation_rules), unified-lock edit test (X_unified_edit_test), runtime/storage cost (X_cost).\n"
        "- **Outputs:** /kaggle/working/lock_dec20d/ (status.json, verdict_dec20d.json, c2_confirmD.json, h3_confirmD.json, a3_train.json, c2_rule.json, donors.json, face_sets_dec20d.json, prereg_dec20d.md, prereg_sha256.txt, logs). No face images are written.\n"
    ),
    code(
        'import subprocess, torch\n'
        'print(subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True).stdout)\n'
        'assert torch.cuda.is_available(), "No GPU"\n'
        'N_GPU = torch.cuda.device_count(); print("GPUs:", N_GPU)'
    ),
    code(
        "!pip -q install diffusers safetensors scikit-image onnxruntime\n"
        "!pip -q install --no-deps facenet-pytorch==2.6.0 lpips==0.1.4"
    ),
    code("""import os, glob, json as _j
W = "/kaggle/working/lock_dec20d"; os.makedirs(W + "/logs", exist_ok=True); os.chdir("/kaggle/working")
INPUT_ROOT = "/kaggle/input"
FFHQ_ROOT = None
for d, sub, fs in os.walk(INPUT_ROOT):
    if "flickrfaceshq" in d.lower() and sum(f.endswith(".png") for f in fs[:50]) > 10:
        FFHQ_ROOT = d; break
PUR = None
for p in glob.glob(INPUT_ROOT + "/**/purifier_confirm_V5_mask8_lp_pur.pt", recursive=True):
    js = p[:-3] + ".json"
    steps = _j.load(open(js))["purifier"]["steps_done"] if os.path.exists(js) else 0
    print("found", p, "steps_done", steps)
    if steps >= 5000:
        PUR = p; break
print("FFHQ:", FFHQ_ROOT, "| V5 purifier:", PUR)
assert FFHQ_ROOT, "FFHQ dataset not found"
assert PUR, "Full V5 purifier (>= 5000 steps) not found in /kaggle/input" """),
]

for n in (
    "cloak_layout.py", "amplitudes_trained.json", "kill_faces_used.txt", "edit_test.py", "extra_test.py",
    "dec16_common.py", "adaptive.py", "dec17_common.py", "cloak17.py", "pilot17.py",
    "dec17b_common.py", "dec19c_common.py", "dec20d_common.py", "lock17.py", "recog2.py", "run20d.py",
    "face_sets_dec17b.json", "face_sets_dec19c.json", "prereg_dec20d.md",
):
    cells.append(wf(n))

cells.append(wf("amps_V5_mask8_lp_pur.json", "lock_dec20d/amps_V5_mask8_lp_pur.json"))
cells.append(code(hash_cell))

cells.append(code("""import subprocess, sys, threading, time, json
py = sys.executable
base = ["--sfhq-root", INPUT_ROOT, "--ffhq-root", FFHQ_ROOT, "--work", W, "--wait-hours", "6", "--purifier", PUR]
def R(cmd, *x): return [py, "run20d.py", cmd] + base + list(x)

status = {"purifier_source": PUR, "prereg_sha256": open(W + "/prereg_sha256.txt").read().strip()}

def run_queue(q, gpu):
    for name, cmd in q:
        t0 = time.time()
        with open(f"{W}/logs/{name}.log", "w") as log:
            rc = subprocess.run(cmd, env=dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), PYTHONUNBUFFERED="1"), stdout=log, stderr=subprocess.STDOUT).returncode
        status[name] = {"returncode": rc, "minutes": round((time.time() - t0) / 60, 1), "gpu": gpu}
        json.dump(status, open(f"{W}/status.json", "w"), indent=1)
        print(name, status[name], flush=True)
        if rc != 0:
            print(f"=== TAIL OF {name}.log ===", flush=True)
            print(open(f"{W}/logs/{name}.log").read()[-2000:], flush=True)

# 1. Prep (calibration thresholds, donor boxes, disjointness assertions, locked rule)
run_queue([("prep", R("prep"))], 0)
assert status["prep"]["returncode"] == 0, "prep failed"

# 2. Parallel GPU queues (2x T4):
#    GPU 0: c2 (~2.2 h: H1, H2, H5, social media)
#    GPU 1: a3 (1.0 h cap on unified-lock images) -> h3 (~3.5 h: H3a, H3b)
q0 = [("c2", R("c2"))]
q1 = [("a3", R("a3", "--cap-hours", "1.0")), ("h3", R("h3"))]
if N_GPU >= 2:
    t0 = threading.Thread(target=run_queue, args=(q0, 0))
    t1 = threading.Thread(target=run_queue, args=(q1, 1))
    t0.start(); t1.start()
    t0.join(); t1.join()
else:
    run_queue(q0 + q1, 0)

# 3. Verdict (Holm-Bonferroni over H1, H2, H3a, H3b, H5)
run_queue([("verdict", R("verdict"))], 0)
print("=== FINAL STATUS ===", flush=True)
print(json.dumps(status, indent=2), flush=True)
if os.path.exists(f"{W}/verdict_dec20d.json"):
    print("=== VERDICT ===", flush=True)
    print(open(f"{W}/logs/verdict.log").read(), flush=True)
"""))

# Verify EVERY Python code cell parses cleanly with ast.parse
for idx, c in enumerate(cells):
    if c["cell_type"] != "code":
        continue
    src = c["source"]
    if src.startswith("%%writefile "):
        first_nl = src.index("\n")
        fname = src[len("%%writefile "):first_nl].strip()
        body = src[first_nl + 1:]
        if fname.endswith(".py"):
            ast.parse(body, filename=fname)
    elif src.startswith("!pip "):
        continue
    else:
        ast.parse(src, filename=f"cell_{idx}.py")

nb = {
    "cells": cells,
    "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.10.0"},
    },
    "nbformat": 4,
    "nbformat_minor": 4,
}

out_nb = os.path.join(OUT, "keyed-cloak-unified-dec20.ipynb")
json.dump(nb, open(out_nb, "w"), indent=1)
print(f"Built {out_nb} ({len(cells)} cells, ast.parse OK on all Python cells, prereg SHA-256: {prereg_sha})")
