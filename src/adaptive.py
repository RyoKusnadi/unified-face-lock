"""Adaptive attacker: a purifier trained against the keyed cloak (Dec 16 follow-up).

Threat: the attacker knows the method and the public trained amplitudes, but not the keys.
So they can make as many cloaked/clean training pairs as they like, with random keys of
their own, and train a network to strip the cloak. Then they edit the purified photo.

Purifier: a small residual U-Net (output = input + correction; widths 32-64-128-256,
GroupNorm, SiLU). Training pairs, made on the fly:
  target  a 256 x 256 crop of a clean 512 x 512 SFHQ face (offset a multiple of 16, random flip)
  input   with probability 1/2 the crop plus the cloak under a fresh random key (the cloak is
          drawn on a 304-pixel canvas and the centre 256 kept, so waves spill in from every
          side as in a real photo), saved as 8 bits and then JPEG 75 as a site serves it;
          otherwise the clean crop saved as JPEG 75 (the attacker does not know which photos
          are cloaked)
  loss L1, Adam (lr 2e-4, cosine to 1e-6), batch 16, mixed precision, at most 20,000 steps
  or 2.5 hours of training, whichever comes first; the network at that point is the one tested.
Training faces: 3,000 SFHQ part 1 faces that are in none of the other sets (kill120,
edit60, calib400, new200; dec16_common.pools), plus 64 more to watch training only.

Test: the 60 edit-test faces, the same keys, thresholds (from the same 400 faces), prompts,
seeds (2 tries) and image-to-image settings as extra_test.py. Arms, each from the served JPEG 75:
  clean, cloak            as in the extra test
  apur_clean, apur_cloak  the served photo passed through the purifier, then edited
Also reported: PSNR of purified photos to the clean original, and the share of the cloak's
pixel signal left after purifying, |P(cloak) - P(clean)| / |cloak - clean| (served JPEGs).

Rule, fixed before the run (Dec 16, 2026, see prereg_dec16.md), defined like G1_pur in
extra_test.py, main face model VGGFace2 (CASIA-WebFace reported too):
  G1_apur  PASS if the purified clean photos still edit mostly fine (share of apur_clean edits
           below the threshold <= 0.5, else "not meaningful") AND the lower end of the 95%
           bootstrap interval of the share of apur_cloak edits below the threshold is >= 0.5.
           FAIL means the adaptive purifier removes the cloak's meaningful effect.

  python adaptive.py --faces-root /kaggle/input --out adaptive_results.json --weights adaptive_purifier.pt
"""
import argparse, io, json, math, os, time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
import edit_test as ET
import dec16_common as DC

STEPS, BATCH, LR, CAP_H, CROP, P_CLOAK = 20000, 16, 2e-4, 2.5, 256, 0.5


class Block(nn.Module):
    def __init__(self, i, o):
        super().__init__()
        self.f = nn.Sequential(nn.Conv2d(i, o, 3, padding=1), nn.GroupNorm(8, o), nn.SiLU(),
                               nn.Conv2d(o, o, 3, padding=1), nn.GroupNorm(8, o), nn.SiLU())
        self.s = nn.Conv2d(i, o, 1) if i != o else nn.Identity()

    def forward(self, x):
        return self.f(x) + self.s(x)


class UNet(nn.Module):
    def __init__(self, w=(32, 64, 128, 256)):
        super().__init__()
        self.inp = nn.Conv2d(3, w[0], 3, padding=1)
        self.down = nn.ModuleList([Block(w[i], w[i]) for i in range(len(w) - 1)])
        self.pool = nn.ModuleList([nn.Conv2d(w[i], w[i + 1], 4, 2, 1) for i in range(len(w) - 1)])
        self.mid = Block(w[-1], w[-1])
        self.up = nn.ModuleList([nn.ConvTranspose2d(w[i + 1], w[i], 4, 2, 1) for i in reversed(range(len(w) - 1))])
        self.dec = nn.ModuleList([Block(2 * w[i], w[i]) for i in reversed(range(len(w) - 1))])
        self.out = nn.Conv2d(w[0], 3, 3, padding=1)
        nn.init.zeros_(self.out.weight); nn.init.zeros_(self.out.bias)

    def forward(self, x):
        h = self.inp(x); skips = []
        for b, p in zip(self.down, self.pool):
            h = b(h); skips.append(h); h = p(h)
        h = self.mid(h)
        for u, d in zip(self.up, self.dec):
            h = d(torch.cat([u(h), skips.pop()], 1))
        return x + self.out(h)


def jpeg75_np(a8):
    return ET.jpeg75(np.ascontiguousarray(a8))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--faces-root", required=True)
    ap.add_argument("--kill-faces", default="kill_faces_used.txt")
    ap.add_argument("--amps", default="amplitudes_trained.json")
    ap.add_argument("--mode", choices=sorted(ET.MODES), default="full")
    ap.add_argument("--steps", type=int, default=STEPS)
    ap.add_argument("--cap-hours", type=float, default=CAP_H)
    ap.add_argument("--n-train", type=int, default=3000)
    ap.add_argument("--size", type=int, default=0)
    ap.add_argument("--crop", type=int, default=CROP)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--pool-args", default="", help="dry run only: n_new,n_edit,n_calib,n_val")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--weights", default="adaptive_purifier.pt")
    ap.add_argument("--examples", default="")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    S = a.size or (128 if a.dry_run else 512)
    C = a.crop
    assert C % 16 == 0 and C <= S
    cfg = dict(ET.MODES[a.mode])
    T0 = time.time()
    torch.manual_seed(1234)

    kw = dict(n_new=200, n_train=a.n_train, n_val=64)
    if a.pool_args:
        nn_, ne, nc, nv = map(int, a.pool_args.split(","))
        kw = dict(n_new=nn_, n_train=a.n_train, n_val=nv, n_edit=ne, n_calib=nc)
    P = DC.pools(a.faces_root, a.kill_faces, **kw)
    faces, calib = P["edit"][:cfg["n_faces"]], P["calib"][:cfg["n_calib"]]
    print(f"train {len(P['train'])}, val {len(P['val'])}, test {len(faces)}, calib {len(calib)} (all disjoint)", flush=True)

    # ------------------------------------------------ training data
    train8 = np.stack([ET.square(f, S) for f in P["train"]])
    val8 = np.stack([ET.square(f, S) for f in P["val"]])
    print(f"faces loaded in {time.time() - T0:.0f} s", flush=True)
    R = 24
    gen_delta, _, J = ET.make_cloak(a.amps, C + 2 * R, dev)        # attacker's own cloaks, random keys
    krng = np.random.default_rng(4040)

    def attacker_delta():
        pkey = bytes(krng.integers(0, 256, 32, dtype=np.uint8).tolist())
        return gen_delta(pkey)[:, R:R + C, R:R + C]

    drng = np.random.default_rng(77)

    def make_pair(src8, idx, ofs=None, cloak=None, flip=None):
        a8 = src8[idx]
        if ofs is None:
            ofs = (int(drng.integers(0, (S - C) // 16 + 1)) * 16, int(drng.integers(0, (S - C) // 16 + 1)) * 16)
        y, x = ofs
        c8 = a8[y:y + C, x:x + C]
        if (drng.random() < 0.5) if flip is None else flip:
            c8 = c8[:, ::-1]
        c8 = np.ascontiguousarray(c8)
        use = (drng.random() < P_CLOAK) if cloak is None else cloak
        in8 = ET.to8(ET.from8(c8, dev) + attacker_delta()) if use else c8
        return jpeg75_np(in8), c8, use

    def batch(src8, n):
        ins, tgs = [], []
        for _ in range(n):
            i8, t8, _ = make_pair(src8, int(drng.integers(0, len(src8))))
            ins.append(i8); tgs.append(t8)
        f = lambda l: torch.tensor(np.stack(l), device=dev).permute(0, 3, 1, 2).float() / 127.5 - 1
        return f(ins), f(tgs)

    # fixed validation pairs: centre crop, alternating cloak / clean
    vpairs = [make_pair(val8, i, ofs=((S - C) // 32 * 16, (S - C) // 32 * 16), cloak=(i % 2 == 0), flip=False)
              for i in range(len(val8))]

    net = UNet().to(dev)
    nparams = sum(p.numel() for p in net.parameters())
    opt = torch.optim.Adam(net.parameters(), lr=LR)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.steps, eta_min=1e-6)
    use_amp = dev == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    @torch.no_grad()
    def purify(imgs8):
        net.eval(); out = []
        for a8 in imgs8:
            x = torch.tensor(np.ascontiguousarray(a8), device=dev).permute(2, 0, 1)[None].float() / 127.5 - 1
            with torch.autocast("cuda", enabled=use_amp):
                y = net(x)
            out.append(ET.to8(y[0].float()))
        net.train()
        return out

    def val_report():
        ps = {True: [], False: [], "jpeg_cloak": [], "jpeg_clean": []}
        outs = purify([p_[0] for p_ in vpairs])
        for (i8, t8, use), o8 in zip(vpairs, outs):
            ps[use].append(10 * np.log10(255 ** 2 / max(1e-9, ((o8.astype(float) - t8) ** 2).mean())))
            ps["jpeg_cloak" if use else "jpeg_clean"].append(10 * np.log10(255 ** 2 / max(1e-9, ((i8.astype(float) - t8) ** 2).mean())))
        return {"psnr_purified_cloak": float(np.mean(ps[True])), "psnr_purified_clean": float(np.mean(ps[False])),
                "psnr_input_cloak": float(np.mean(ps["jpeg_cloak"])), "psnr_input_clean": float(np.mean(ps["jpeg_clean"]))}

    log = [{"step": 0, **val_report()}]
    print("val before training:", log[-1], flush=True)
    t_train = time.time(); step = 0; stop = "steps"; run_loss = 0.0
    net.train()
    while step < a.steps:
        if time.time() - t_train > a.cap_hours * 3600:
            stop = "time cap"; break
        xin, xt = batch(train8, BATCH if not a.dry_run else 4)
        with torch.autocast("cuda", enabled=use_amp):
            loss = F.l1_loss(net(xin).float(), xt)
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward(); scaler.step(opt); scaler.update(); sched.step()
        step += 1; run_loss += float(loss)
        if step % 500 == 0 or step == a.steps:
            v = val_report(); log.append({"step": step, "loss": run_loss / (500 if step % 500 == 0 else step % 500 or 1), **v})
            run_loss = 0.0
            print(f"step {step}, {time.time() - t_train:.0f} s: {log[-1]}", flush=True)
    train_s = time.time() - t_train
    torch.save(net.state_dict(), a.weights)
    print(f"training stopped ({stop}) at step {step} after {train_s:.0f} s", flush=True)

    # ------------------------------------------------ test: image-to-image edits
    fid = ET.FaceID(dev, a.dry_run)
    cal = [c for c in (fid.embed(ET.square(f, S)) for f in calib) if c is not None]
    thr = {}
    for m in ET.FACE_MODELS:
        E = torch.stack([c[m] for c in cal]); sims = (E @ E.T)[torch.triu_indices(len(E), len(E), 1).unbind()]
        thr[m] = {"threshold": float(torch.quantile(sims, 1 - ET.FMR)), "impostor_pairs": int(sims.numel())}
    print("thresholds:", {m: round(v["threshold"], 4) for m, v in thr.items()}, flush=True)
    delta, _, _ = ET.make_cloak(a.amps, S, dev)
    edit = ET.load_editor("img2img", dev, a.dry_run)
    ARMS = ("clean", "cloak", "apur_clean", "apur_cloak")
    rng = np.random.default_rng(a.seed)
    recs, edits = [], []
    for i, f in enumerate(faces):
        x8 = ET.square(f, S); x = ET.from8(x8, dev)
        pkey = bytes(rng.integers(0, 256, 32, dtype=np.uint8).tolist())       # same keys as edit_test.py
        ck8 = ET.to8(x + delta(pkey))
        ref, box = fid.embed(x8), fid.box(x8)
        rec = {"file": os.path.basename(f), "face_found_in_original": ref is not None}
        if ref is None or box is None:
            recs.append(rec); continue
        ins = {"clean": ET.jpeg75(x8), "cloak": ET.jpeg75(ck8)}
        ins["apur_clean"], ins["apur_cloak"] = purify([ins["clean"], ins["cloak"]])
        p_ = lambda u: float(10 * np.log10(255 ** 2 / max(1e-9, ((u.astype(float) - x8) ** 2).mean())))
        rec["psnr_to_original_db"] = {k: p_(v) for k, v in ins.items()}
        sig = np.linalg.norm(ins["cloak"].astype(float) - ins["clean"])
        rec["cloak_signal_left"] = float(np.linalg.norm(ins["apur_cloak"].astype(float) - ins["apur_clean"]) / max(sig, 1e-9))
        prompt = ET.PROMPTS["img2img"][i % len(ET.PROMPTS["img2img"])]
        for k in range(cfg["tries"]):
            seed = a.seed * 100000 + i * 100 + k                               # same seeds as edit_test.py
            outs, _ = edit([ins[arm] for arm in ARMS], prompt, seed)
            for arm, o in zip(ARMS, outs):
                e = fid.embed(o)
                edits.append({"face": i, "try": k, "arm": arm, "detected": e is not None,
                              "sim": None if e is None else {m: float(e[m] @ ref[m]) for m in ET.FACE_MODELS}})
        rec["no_edit"] = {arm: (lambda e: None if e is None else {m: float(e[m] @ ref[m]) for m in ET.FACE_MODELS})(fid.embed(im))
                          for arm, im in ins.items()}
        recs.append(rec)
        if i == 0 and a.examples:
            Image.fromarray(np.concatenate([np.concatenate([ins[arm] for arm in ARMS], 1),
                                            np.concatenate(outs, 1)], 0)).resize((len(ARMS) * 192, 384)).save(a.examples, quality=90)
        if i % 10 == 0:
            print(f"face {i + 1}/{len(faces)} done, {time.time() - T0:.0f} s", flush=True)

    thr_v = {m: thr[m]["threshold"] for m in ET.FACE_MODELS}
    fidx = sorted({e["face"] for e in edits})
    sim0 = lambda e, m: e["sim"][m] if e["sim"] else 0.0
    below = lambda e, m: e["sim"] is None or e["sim"][m] < thr_v[m]
    per = lambda arm, fn: [np.mean([fn(e) for e in edits if e["face"] == f_ and e["arm"] == arm]) for f_ in fidx]
    B = cfg["boot"]; res = {"arms": {}, "verdict": {}}
    for m in ET.FACE_MODELS:
        for arm in ARMS:
            res["arms"].setdefault(arm, {})[m] = {"share_below_threshold": ET.boot_ci(per(arm, lambda e: below(e, m)), B),
                                                  "mean_similarity": ET.boot_ci(per(arm, lambda e: sim0(e, m)), B)}
        ck, cc = res["arms"]["apur_cloak"][m]["share_below_threshold"], res["arms"]["apur_clean"][m]["share_below_threshold"]
        diff = ET.boot_ci(np.array(per("apur_cloak", lambda e: below(e, m)), float) - np.array(per("apur_clean", lambda e: below(e, m)), float), B, seed=1)
        meaningful = bool(cc and cc["mean"] <= 0.5)
        res["verdict"][m] = {"G1_apur_meaningful": meaningful, "G1_apur_pass": bool(meaningful and ck and ck["ci95"][0] >= 0.5),
                             "apur_cloak_minus_apur_clean_share": diff}
    good = [r for r in recs if "cloak_signal_left" in r]
    res["cloak_signal_left"] = ET.boot_ci([r["cloak_signal_left"] for r in good], B)
    res["psnr_to_original_db"] = {k: ET.boot_ci([r["psnr_to_original_db"][k] for r in good], B) for k in ARMS}
    prelim = a.mode != "full" or a.dry_run
    out = {"format": "keyed-cloak-adaptive/v1", "mode": a.mode, "dry_run": a.dry_run, "preliminary": prelim, "size": S,
           "config": cfg, "seed": a.seed, "thresholds": thr,
           "purifier": {"params": nparams, "steps_done": step, "stopped_by": stop, "train_seconds": round(train_s),
                        "batch": BATCH, "lr": LR, "crop": C, "p_cloak": P_CLOAK, "n_train_faces": len(P["train"]),
                        "log": log},
           "rules": __doc__.split("Rule, fixed before the run")[1].split("python adaptive")[0].strip(),
           "results": res, "faces": recs, "edits": edits, "seconds": round(time.time() - T0)}
    json.dump(out, open(a.out, "w"), indent=1)
    print(f"wrote {a.out}", "(PRELIMINARY)" if prelim else "(FULL RUN)")
    for m in ET.FACE_MODELS:
        print(m, json.dumps({arm: round(res["arms"][arm][m]["share_below_threshold"]["mean"], 3) for arm in ARMS}),
              json.dumps(res["verdict"][m]))
    print("cloak signal left after purifying:", res["cloak_signal_left"])


if __name__ == "__main__":
    main()
