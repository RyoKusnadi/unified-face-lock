"""Follow-up tests for the paper's open points, on the one editor the cloak stops (image-to-image).

Same 60 faces, keys, thresholds and image-to-image settings as the full edit test
(edit_test.py, settings v2, seed 0). New inputs, all decided before the run:

  clean, cloak      as in the edit test (a repeat, to check the run matches)
  box_unlocked      the cloak lifted only inside the face box (MTCNN box enlarged 1.3x),
                    the way the platform unlocks one face; the rest stays cloaked
  filt_clean,       the wide band-stop filter of the paper (0.07 to 0.35 cycles per pixel
  filt_cloak        removed), applied to the served JPEG before editing
  pur_clean,        an off-the-shelf image-to-image "purifier" pass on the served JPEG
  pur_cloak         (SD 1.5, strength 0.2, prompt "a high quality photo", 30 steps), then the edit

Rules, fixed before the run (main face model VGGFace2; CASIA-WebFace reported too):
  G2-box     mean similarity of clean edits minus box-unlocked edits; pass if the upper end
             of the 95% bootstrap interval over faces is <= 0.03 (the paper's G2 bar)
  G1-filter  share of filtered cloaked edits below the threshold; pass if the lower end of
             its 95% interval is >= 0.5 and at most half of filtered clean edits fall below
  G1-purify  the same for the purified inputs
  latent     SD autoencoder latents of the lossless files: change inside the face box after a
             box unlock, as a share of the change the cloak caused there (0 = fully undone)

  python extra_test.py run --faces-root DIR --amps amplitudes_trained.json \
        --kill-faces kill_faces_used.txt --mode full --out extra_results.json
"""
import argparse, json, os, random, time
import numpy as np
import torch
from PIL import Image
import edit_test as ET

ARMS = ("clean", "cloak", "box_unlocked", "filt_clean", "filt_cloak", "pur_clean", "pur_cloak")
PURIFY = dict(strength=0.2, prompt="a high quality photo", steps=30, guidance=7.5)
BAND = (0.07, 0.35)
BOX_SCALE = 1.3
SETTINGS = {"version": 1, "edit_test_settings": ET.SETTINGS, "purify": PURIFY, "band_stop": BAND,
            "box_scale": BOX_SCALE, "editor": "img2img"}


def band_stop(a8):
    x = a8.astype(np.float64)
    H, W = x.shape[:2]
    fy = np.fft.fftfreq(H)[:, None]; fx = np.fft.rfftfreq(W)[None, :]
    keep = ~((np.hypot(fy, fx) >= BAND[0]) & (np.hypot(fy, fx) <= BAND[1]))
    out = np.stack([np.fft.irfft2(np.fft.rfft2(x[..., c]) * keep, s=(H, W)) for c in range(3)], -1)
    return np.clip(np.round(out), 0, 255).astype(np.uint8)


def grow(box, S, k=BOX_SCALE):
    x0, y0, x1, y1 = box
    cx, cy, hw, hh = (x0 + x1) / 2, (y0 + y1) / 2, (x1 - x0) * k / 2, (y1 - y0) * k / 2
    return [max(0, int(cx - hw)), max(0, int(cy - hh)), min(S, int(np.ceil(cx + hw))), min(S, int(np.ceil(cy + hh)))]


def cmd_run(a):
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    cfg = dict(ET.MODES[a.mode])
    if a.n_faces: cfg["n_faces"] = a.n_faces
    if a.n_calib: cfg["n_calib"] = a.n_calib
    S = a.size or (128 if a.dry_run else 512)
    t_start = time.time()
    faces, calib, n_left = ET.find_faces(a.faces_root, cfg["n_faces"], cfg["n_calib"], ET.load_kill_faces(a.kill_faces))
    print(f"{len(faces)} faces, {len(calib)} for the threshold; left out {n_left} kill-test faces", flush=True)
    delta, _, J = ET.make_cloak(a.amps, S, dev)
    fid = ET.FaceID(dev, a.dry_run)
    cal = [c for c in (fid.embed(ET.square(f, S)) for f in calib) if c is not None]
    thr = {}
    for m in ET.FACE_MODELS:
        E = torch.stack([c[m] for c in cal]); sims = (E @ E.T)[torch.triu_indices(len(E), len(E), 1).unbind()]
        thr[m] = {"threshold": float(torch.quantile(sims, 1 - ET.FMR)), "impostor_pairs": int(sims.numel())}
    print("thresholds:", {m: round(v["threshold"], 4) for m, v in thr.items()}, flush=True)

    edit = ET.load_editor("img2img", dev, a.dry_run)
    if a.dry_run:
        purify = lambda imgs, seed: edit(imgs, "", seed)[0]
        vae = None
    else:
        from diffusers import StableDiffusionImg2ImgPipeline
        kw = dict(torch_dtype=torch.float16, safety_checker=None, requires_safety_checker=False)
        try:
            p = StableDiffusionImg2ImgPipeline.from_pretrained("stable-diffusion-v1-5/stable-diffusion-v1-5",
                                                               variant="fp16", **kw).to(dev)
        except Exception:
            p = StableDiffusionImg2ImgPipeline.from_pretrained("stable-diffusion-v1-5/stable-diffusion-v1-5", **kw).to(dev)
        p.set_progress_bar_config(disable=True)
        vae = p.vae

        def purify(imgs, seed):
            r = p(prompt=[PURIFY["prompt"]] * len(imgs), image=[Image.fromarray(x) for x in imgs],
                  strength=PURIFY["strength"], num_inference_steps=PURIFY["steps"], guidance_scale=PURIFY["guidance"],
                  generator=[torch.Generator(dev).manual_seed(seed) for _ in imgs])
            return [np.asarray(im.convert("RGB")) for im in r.images]

    @torch.no_grad()
    def latent(a8):
        x = ET.from8(a8, dev)[None]
        if vae is None:
            return torch.nn.functional.avg_pool2d(x, 8)[0]
        return vae.encode(x.half()).latent_dist.mean.float()[0]

    rng = np.random.default_rng(a.seed)
    recs, edits = [], []
    for i, f in enumerate(faces):
        x8 = ET.square(f, S); x = ET.from8(x8, dev)
        pkey = bytes(rng.integers(0, 256, 32, dtype=np.uint8).tolist())      # same keys as edit_test.py
        d = delta(pkey)
        cloaked8 = ET.to8(x + d)
        ref, box = fid.embed(x8), fid.box(x8)
        rec = {"file": os.path.basename(f), "face_found_in_original": ref is not None, "box": box}
        if ref is None or box is None:
            recs.append(rec); continue
        b = grow(box, S); rec["unlock_box"] = b
        un8 = ET.to8(ET.from8(cloaked8, dev) - d)
        box8 = cloaked8.copy(); box8[b[1]:b[3], b[0]:b[2]] = un8[b[1]:b[3], b[0]:b[2]]
        rec["box_exact_fraction"] = float((box8[b[1]:b[3], b[0]:b[2]] == x8[b[1]:b[3], b[0]:b[2]]).mean())
        # latent change inside the box (lossless files and after JPEG 75)
        lb = [b[0] // 8 + 1, b[1] // 8 + 1, b[2] // 8 - 1, b[3] // 8 - 1]
        lat = {}
        for tag, fn in (("lossless", lambda z: z), ("jpeg75", ET.jpeg75)):
            zc, zk, zb = latent(fn(x8)), latent(fn(cloaked8)), latent(fn(box8))
            ins = lambda z: z[:, lb[1]:lb[3], lb[0]:lb[2]]
            m = torch.ones_like(zc[0], dtype=torch.bool); m[lb[1]:lb[3], lb[0]:lb[2]] = False
            lat[tag] = {"inside_box_share_left": float((ins(zb) - ins(zc)).norm() / (ins(zk) - ins(zc)).norm()),
                        "outside_box_share_left": float((zb - zc)[:, m].norm() / (zk - zc)[:, m].norm())}
        rec["latent"] = lat
        ins = {"clean": ET.jpeg75(x8), "cloak": ET.jpeg75(cloaked8), "box_unlocked": ET.jpeg75(box8)}
        ins["filt_clean"], ins["filt_cloak"] = band_stop(ins["clean"]), band_stop(ins["cloak"])
        pc, pk = purify([ins["clean"], ins["cloak"]], a.seed * 100000 + i * 100 + 99)
        ins["pur_clean"], ins["pur_cloak"] = pc, pk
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
        rec["psnr_db"] = {arm: float(10 * np.log10(255 ** 2 / max(1e-9, ((ins[arm].astype(float) - x8) ** 2).mean())))
                          for arm in ins}
        recs.append(rec)
        if i == 0 and a.examples:
            Image.fromarray(np.concatenate([np.concatenate([ins[arm] for arm in ARMS], 1),
                                            np.concatenate(outs, 1)], 0)).resize((len(ARMS) * 192, 384)).save(a.examples, quality=90)
        if i % 10 == 0:
            print(f"face {i + 1}/{len(faces)} done, {time.time() - t_start:.0f} s", flush=True)

    # verdicts
    thr_v = {m: thr[m]["threshold"] for m in ET.FACE_MODELS}
    fidx = sorted({e["face"] for e in edits})
    sim0 = lambda e, m: e["sim"][m] if e["sim"] else 0.0
    below = lambda e, m: e["sim"] is None or e["sim"][m] < thr_v[m]
    per = lambda arm, fn: [np.mean([fn(e) for e in edits if e["face"] == f and e["arm"] == arm]) for f in fidx]
    B = cfg["boot"]; res = {"arms": {}, "verdict": {}}
    for m in ET.FACE_MODELS:
        for arm in ARMS:
            res["arms"].setdefault(arm, {})[m] = {"share_below_threshold": ET.boot_ci(per(arm, lambda e: below(e, m)), B),
                                                  "mean_similarity": ET.boot_ci(per(arm, lambda e: sim0(e, m)), B)}
        g2 = ET.boot_ci(np.array(per("clean", lambda e: sim0(e, m))) - np.array(per("box_unlocked", lambda e: sim0(e, m))), B, seed=1)
        v = {"G2_box_clean_minus_box_unlocked": g2, "G2_box_pass": bool(g2 and g2["ci95"][1] <= 0.03)}
        for tag in ("filt", "pur"):
            ck, cc = res["arms"][f"{tag}_cloak"][m]["share_below_threshold"], res["arms"][f"{tag}_clean"][m]["share_below_threshold"]
            v[f"G1_{tag}_meaningful"] = bool(cc and cc["mean"] <= 0.5)
            v[f"G1_{tag}_pass"] = bool(v[f"G1_{tag}_meaningful"] and ck and ck["ci95"][0] >= 0.5)
        res["verdict"][m] = v
    L = [r["latent"] for r in recs if "latent" in r]
    res["latent"] = {tag: {k: ET.boot_ci([l[tag][k] for l in L], B) for k in L[0][tag]} for tag in L[0]} if L else None
    prelim = a.mode != "full" or a.dry_run
    out = {"format": "keyed-cloak-extra-results/v1", "mode": a.mode, "dry_run": a.dry_run, "preliminary": prelim,
           "size": S, "config": cfg, "settings": SETTINGS, "seed": a.seed, "thresholds": thr,
           "amplitudes_note": J.get("note"), "rules": __doc__.split("Rules, fixed before the run")[1].split("python extra_test")[0].strip(),
           "results": res, "faces": recs, "edits": edits, "seconds": round(time.time() - t_start)}
    json.dump(out, open(a.out, "w"), indent=1)
    print(f"wrote {a.out} in {time.time() - t_start:.0f} s", "(PRELIMINARY)" if prelim else "(FULL RUN)")
    for m in ET.FACE_MODELS:
        print(m, json.dumps({arm: round(res["arms"][arm][m]["share_below_threshold"]["mean"], 3) for arm in ARMS}),
              json.dumps({k: (round(v["mean"], 4), [round(c, 4) for c in v["ci95"]]) if isinstance(v, dict) else v
                          for k, v in res["verdict"][m].items()}))
    if res["latent"]:
        print("latent:", json.dumps({t: {k: round(v["mean"], 3) for k, v in d.items()} for t, d in res["latent"].items()}))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--faces-root", required=True)
    r.add_argument("--mode", choices=sorted(ET.MODES), default="quick")
    r.add_argument("--amps", default="amplitudes_trained.json")
    r.add_argument("--kill-faces", default="kill_faces_used.txt")
    r.add_argument("--n-faces", type=int, default=0)
    r.add_argument("--n-calib", type=int, default=0)
    r.add_argument("--size", type=int, default=0)
    r.add_argument("--seed", type=int, default=0)
    r.add_argument("--examples", default="")
    r.add_argument("--dry-run", action="store_true")
    r.add_argument("--out", required=True)
    a = ap.parse_args()
    torch.manual_seed(a.seed)
    cmd_run(a)


if __name__ == "__main__":
    main()
