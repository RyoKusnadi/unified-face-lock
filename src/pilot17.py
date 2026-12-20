"""Dec 17: try to fix the cloak (less visible, harder to purify) and map the trade-off.

Subcommands (all on the TUNING faces unless --set confirm is given):
  thresholds  match thresholds (FMR 1e-3) from the Dec 16 threshold faces: SFHQ calib400, FFHQ calib400
  train       train the amplitudes of a variant (V3, V4, V5): SD VAE (sd-vae-ft-mse) latent push under
              EOT (random rescale 0.5-1.25; JPEG 75 half the time, straight-through), minus an LPIPS
              (AlexNet) penalty, plus for V5 the push measured after the v14 adaptive purifier;
              1000 steps, batch 4, Adam lr 0.05, 256 crops of SFHQ training faces, random layouts
  eval        per variant and face: visibility (LPIPS, SSIM, PSNR; lossless; whole and face box),
              image-to-image edits (extra_test settings, 2 tries) of clean / cloak / box_unlocked,
              and the latent push against same-budget band noise (same gain map) after JPEG 75 and
              after JPEG 75 + 2x downscale (256 crops, 4 keys)
  purifier    the Dec 16 adaptive attacker recipe against the variant (residual U-Net, L1, Adam 2e-4
              cosine, batch 16, half cloaked with random keys / half clean, JPEG 75, 256 crops, the
              3,000 SFHQ training faces, at most 20,000 steps or 2.5 h), then image-to-image edits of
              clean / cloak / apur_clean / apur_cloak and the share of the cloak's signal left.
              Faster data path than Dec 16 (batched waves on the GPU, random layouts with the key
              tree's distribution, JPEG in threads), so the attacker gets more steps in the same time.
"""
import argparse, json, math, os, time, io
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
import edit_test as ET
import extra_test as EX
import dec17_common as DS
import cloak17 as CK

POOL = ThreadPoolExecutor(4)


def faces_for(a, S_):
    out = []
    for ds in ("sfhq", "ffhq"):
        out += [(ds, f) for f in S_[f"{ds}_{a.set}"][: a.n_faces or None]]
    return out


def jpeg_batch(a8s):
    return list(POOL.map(lambda z: ET.jpeg75(np.ascontiguousarray(z)), a8s))


def psnr(u, v):
    return float(10 * np.log10(255 ** 2 / max(1e-9, ((u.astype(float) - v) ** 2).mean())))


def load_thr(a):
    return json.load(open(os.path.join(a.work, "thresholds.json")))


def embed_sim(fid, im, ref):
    e = fid.embed(im)
    return None if e is None else {m: float(e[m] @ ref[m]) for m in ET.FACE_MODELS}


def summarize(edits, arms, thr, B, key="arm"):
    """edits: list of dict(ds, face, arm, sim). Returns per ds and pooled share below threshold, mean sim."""
    res = {}
    for scope in ("sfhq", "ffhq", "pooled"):
        E = [e for e in edits if scope == "pooled" or e["ds"] == scope]
        fidx = sorted({(e["ds"], e["face"]) for e in E})
        if not fidx:
            continue
        r = {}
        for m in ET.FACE_MODELS:
            per = lambda arm, fn: [np.mean([fn(e) for e in E if (e["ds"], e["face"]) == f and e[key] == arm]) for f in fidx]
            below = lambda e: e["sim"] is None or e["sim"][m] < thr[e["ds"]][m]["threshold"]
            sim0 = lambda e: e["sim"][m] if e["sim"] else 0.0
            r[m] = {arm: {"share_below": ET.boot_ci(per(arm, below), B), "mean_sim": ET.boot_ci(per(arm, sim0), B)} for arm in arms}
            r[m]["_per_face_sim"] = {arm: per(arm, sim0) for arm in arms}
            r[m]["_per_face_below"] = {arm: per(arm, below) for arm in arms}
        res[scope] = r
    return res


# ---------------------------------------------------------------- thresholds
def cmd_thresholds(a):
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    S_ = DS.sets(a.sfhq_root, a.ffhq_root, a.kill_faces, a.dry_run)
    S = 128 if a.dry_run else 512
    fid = ET.FaceID(dev, a.dry_run); out = {}
    for ds in ("sfhq", "ffhq"):
        cal = [c for c in (fid.embed(ET.square(f, S)) for f in S_[f"{ds}_calib"]) if c is not None]
        out[ds] = {}
        for m in ET.FACE_MODELS:
            E = torch.stack([c[m] for c in cal]); sims = (E @ E.T)[torch.triu_indices(len(E), len(E), 1).unbind()]
            out[ds][m] = {"threshold": float(torch.quantile(sims, 1 - ET.FMR)), "impostor_pairs": int(sims.numel())}
    json.dump(out, open(os.path.join(a.work, "thresholds.json"), "w"), indent=1)
    json.dump({k: [os.path.basename(f) for f in v] for k, v in S_.items()}, open(os.path.join(a.work, "face_sets.json"), "w"))
    print("thresholds:", json.dumps(out))


# ---------------------------------------------------------------- train amplitudes
def cmd_train(a):
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    C = CK.Cloak(a.variant, dev, a.work); v = C.v
    assert v["amps"] == "train"
    torch.manual_seed(11); rng = np.random.default_rng(11)
    S_ = DS.sets(a.sfhq_root, a.ffhq_root, a.kill_faces, a.dry_run)
    S = 128 if a.dry_run else 512; Cc = 64 if a.dry_run else 256
    imgs = np.stack([ET.square(f, S) for f in S_["amp_train"][: (40 if a.dry_run else 600)]])
    from diffusers import AutoencoderKL
    if a.dry_run:
        vae = AutoencoderKL(in_channels=3, out_channels=3, latent_channels=4, down_block_types=("DownEncoderBlock2D",) * 4,
                            up_block_types=("UpDecoderBlock2D",) * 4, block_out_channels=(32, 64, 64, 64), layers_per_block=1, norm_num_groups=32)
        lp = lambda u, w: ((u - w) ** 2).mean((1, 2, 3)) * 10
    else:
        vae = AutoencoderKL.from_pretrained("stabilityai/sd-vae-ft-mse")
        import lpips
        lpn = lpips.LPIPS(net="alex", verbose=False).to(dev).eval().requires_grad_(False)
        lp = lambda u, w: lpn(u, w).flatten()
    vae = vae.to(dev).eval().requires_grad_(False)
    enc = lambda x: vae.encode(x).latent_dist.mean
    pur = None
    if v["pur_w"] > 0:
        import adaptive as AD
        pur = AD.UNet().to(dev).eval().requires_grad_(False)
        if not a.dry_run:
            pur.load_state_dict(torch.load(a.v14_purifier, map_location=dev))
    def jpeg_t(x):
        a8 = ((x.detach().clamp(-1, 1) + 1) * 127.5).round().byte().permute(0, 2, 3, 1).cpu().numpy()
        j = np.stack(jpeg_batch(list(a8)))
        return torch.tensor(j, device=dev).permute(0, 3, 1, 2).float() / 127.5 - 1
    jst = lambda x: x + (jpeg_t(x) - x).detach()
    rel = lambda z1, z0: ((z1 - z0) ** 2).mean((1, 2, 3)) / (z0 ** 2).mean((1, 2, 3))
    A = C.init_amps().clone().requires_grad_()
    opt = torch.optim.Adam([A], lr=0.05)
    steps = a.steps or (20 if a.dry_run else 1000); log = []; T0 = time.time()
    for s in range(steps):
        idx = rng.integers(0, len(imgs), 4)
        ys, xs = rng.integers(0, (S - Cc) // 8 + 1, 4) * 8, rng.integers(0, (S - Cc) // 8 + 1, 4) * 8
        x = torch.tensor(np.stack([imgs[i][y:y + Cc, xx:xx + Cc] for i, y, xx in zip(idx, ys, xs)]), device=dev).permute(0, 3, 1, 2).float() / 127.5 - 1
        G = C.CELL * 2 + Cc   # draw on a bigger canvas so waves spill in from every side
        fld = C.fields(C.random_layouts(4, G, rng), G, A)[:, :, C.CELL:C.CELL + Cc, C.CELL:C.CELL + Cc]
        g = C.gain_up(C.gain_grid(x), Cc, Cc)
        d = C.delta(fld, g)
        xd = (x + d).clamp(-1, 1)
        sc = float(np.exp(rng.uniform(math.log(0.5), math.log(1.25)))); use_j = rng.random() < 0.5
        def T(z):
            z = jst(z) if use_j else z
            n = max(8, int(round(Cc * sc / 8)) * 8)
            return F.interpolate(z, size=(n, n), mode="bilinear", antialias=True, align_corners=False) if sc != 1 else z
        push = rel(enc(T(xd)), enc(T(x)).detach()).mean()
        loss = -push + v["lpips_w"] * lp(xd, x).mean()
        pp = torch.tensor(0.0)
        if pur is not None:
            pp = rel(enc(pur(jst(xd))), enc(pur(jpeg_t(x))).detach()).mean()
            loss = loss - v["pur_w"] * pp
        opt.zero_grad(); loss.backward(); opt.step()
        if s % 100 == 0 or s == steps - 1:
            log.append({"step": s, "push": float(push), "lpips": float(lp(xd, x).mean()), "pur_push": float(pp), "sec": round(time.time() - T0)})
            print(log[-1], flush=True)
    C.save_amps(A, os.path.join(a.work, f"amps_{a.variant}.json"),
                f"dec17 pilot {a.variant}: {steps} steps, batch 4, lr 0.05, lpips_w {v['lpips_w']}, pur_w {v['pur_w']}, sd-vae-ft-mse")
    json.dump(log, open(os.path.join(a.work, f"train_{a.variant}.json"), "w"), indent=1)


# ---------------------------------------------------------------- eval
def cmd_eval(a):
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    from skimage.metrics import structural_similarity as ssim_fn
    S_ = DS.sets(a.sfhq_root, a.ffhq_root, a.kill_faces, a.dry_run)
    S = 128 if a.dry_run else 512; SL = 64 if a.dry_run else 256
    faces = faces_for(a, S_); thr = load_thr(a)
    fid = ET.FaceID(dev, a.dry_run); lp = ET.lpips_fn(dev, a.dry_run)
    edit = ET.load_editor("img2img", dev, a.dry_run)
    from diffusers import AutoencoderKL
    if a.dry_run:
        vae = AutoencoderKL(in_channels=3, out_channels=3, latent_channels=4, down_block_types=("DownEncoderBlock2D",) * 4,
                            up_block_types=("UpDecoderBlock2D",) * 4, block_out_channels=(32, 64, 64, 64), layers_per_block=1, norm_num_groups=32)
    else:
        vae = AutoencoderKL.from_pretrained("stabilityai/sd-vae-ft-mse")
    vae = vae.to(dev).eval().requires_grad_(False)
    enc = lambda x: vae.encode(x).latent_dist.mean
    rel = lambda z1, z0: float(((z1 - z0) ** 2).mean() / (z0 ** 2).mean())
    tries = 1 if a.dry_run else 2; B = 200 if a.dry_run else 2000
    # pre-compute per face: clean image, ref embedding, box, clean edits (shared by all variants)
    pre = []
    for i, (ds, f) in enumerate(faces):
        x8 = ET.square(f, S); ref, box = fid.embed(x8), fid.box(x8)
        pre.append((ds, f, x8, ref, box))
    for vname in a.variants.split(","):
        C = CK.Cloak(vname, dev, a.work)
        assert C.A is not None, f"no amplitudes for {vname}"
        rng = np.random.default_rng(1717)
        T0 = time.time(); recs, edits = [], []
        for i, (ds, f, x8, ref, box) in enumerate(pre):
            pkey = bytes(rng.integers(0, 256, 32, dtype=np.uint8).tolist())
            if ref is None or box is None:
                recs.append({"ds": ds, "file": os.path.basename(f), "skipped": True}); continue
            x = ET.from8(x8, dev)
            with torch.no_grad():
                d, grid = C.delta_for(x, pkey)
            ck8 = ET.to8(x + d); b = EX.grow(box, S)
            un8 = ET.to8(ET.from8(ck8, dev) - d)
            bx8 = ck8.copy(); bx8[b[1]:b[3], b[0]:b[2]] = un8[b[1]:b[3], b[0]:b[2]]
            cr = lambda z: np.ascontiguousarray(z[b[1]:b[3], b[0]:b[2]])
            rec = {"ds": ds, "file": os.path.basename(f), "box": b,
                   "vis": {"whole": {"lpips": lp(x8, ck8), "ssim": float(ssim_fn(x8, ck8, channel_axis=2, data_range=255)), "psnr": psnr(ck8, x8)},
                           "box": {"lpips": lp(cr(x8), cr(ck8)), "ssim": float(ssim_fn(cr(x8), cr(ck8), channel_axis=2, data_range=255)), "psnr": psnr(cr(ck8), cr(x8))}},
                   "box_exact_fraction": float((cr(bx8) == cr(x8)).mean()),
                   "mean_gain": None if grid is None else float(grid.mean())}
            ins = dict(zip(("clean", "cloak", "box_unlocked"), jpeg_batch([x8, ck8, bx8])))
            prompt = ET.PROMPTS["img2img"][i % len(ET.PROMPTS["img2img"])]
            for k in range(tries):
                outs, _ = edit([ins[k_] for k_ in ins], prompt, 1717 * 1000 + i * 10 + k)
                for arm, o in zip(ins, outs):
                    edits.append({"ds": ds, "face": i, "try": k, "arm": arm, "sim": embed_sim(fid, o, ref)})
            # latent push vs same-budget band noise with the same gain map, at 256
            xl8 = np.asarray(Image.fromarray(x8).resize((SL, SL), Image.LANCZOS)); xl = ET.from8(xl8, dev)
            gl = C.gain_up(C.gain_grid(xl[None]), SL, SL)
            with torch.no_grad():
                zj = enc(ET.from8(ET.jpeg75(xl8), dev)[None]); zj2 = enc(F.interpolate(ET.from8(ET.jpeg75(xl8), dev)[None], scale_factor=0.5, mode="bilinear", antialias=True))
                lat = {"cloak": {"j": [], "j2": []}, "band": {"j": [], "j2": []}}
                for kk in range(4):
                    kl = bytes(rng.integers(0, 256, 32, dtype=np.uint8).tolist())
                    dc = C.delta(C.fields([C.key_layout(kl, SL)], SL), gl)[0]
                    z = torch.randn(3, SL, SL, generator=torch.Generator().manual_seed(i * 100 + kk)).to(dev)
                    fy = torch.fft.fftfreq(SL, device=dev)[:, None]; fx = torch.fft.rfftfreq(SL, device=dev)[None, :]
                    rad = (fy ** 2 + fx ** 2).sqrt(); m = ((rad >= 0.07) & (rad <= 0.35)).float()
                    z = torch.fft.irfft2(torch.fft.rfft2(z) * m, s=(SL, SL)); z = z / z.pow(2).mean().sqrt()
                    dn = (C.scale * CK.EPS8 * gl * torch.tanh(3 * z))[0]     # band_linf of kill_test.py, same scale and gain
                    for nm, dd in (("cloak", dc), ("band", dn)):
                        j8 = ET.jpeg75(ET.to8(xl + dd)); jt = ET.from8(j8, dev)[None]
                        lat[nm]["j"].append(rel(enc(jt), zj))
                        lat[nm]["j2"].append(rel(enc(F.interpolate(jt, scale_factor=0.5, mode="bilinear", antialias=True)), zj2))
            rec["latent"] = {nm: {c: float(np.mean(v)) for c, v in d_.items()} for nm, d_ in lat.items()}
            recs.append(rec)
            if i % 10 == 0:
                print(f"[{vname}] face {i + 1}/{len(pre)}, {time.time() - T0:.0f} s", flush=True)
            if i == 0 and a.examples:
                Image.fromarray(np.concatenate([np.concatenate(list(ins.values()), 1), np.concatenate(outs, 1)], 0)).resize((576, 384)).save(
                    os.path.join(a.work, f"examples_{vname}.jpg"), quality=90)
        res = {"edits": summarize(edits, ("clean", "cloak", "box_unlocked"), thr, B)}
        G = [r for r in recs if "vis" in r]
        for scope in ("sfhq", "ffhq", "pooled"):
            R_ = [r for r in G if scope == "pooled" or r["ds"] == scope]
            if not R_:
                continue
            e = res["edits"][scope]["vggface2"]
            g2 = ET.boot_ci(np.array(e["_per_face_sim"]["clean"]) - np.array(e["_per_face_sim"]["box_unlocked"]), B, seed=1)
            ratio = {}
            for c in ("j", "j2"):
                num = np.array([r["latent"]["cloak"][c] for r in R_]); den = np.array([r["latent"]["band"][c] for r in R_])
                br = np.random.default_rng(123); bs = [num[ii].mean() / den[ii].mean() for ii in (br.integers(0, len(num), len(num)) for _ in range(B))]
                ratio[c] = {"ratio": float(num.mean() / den.mean()), "ci95": [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))],
                            "cloak_mean": float(num.mean()), "band_mean": float(den.mean())}
            res[scope] = {"n": len(R_), "G1_cloak_share_below": e["cloak"]["share_below"], "clean_share_below": e["clean"]["share_below"],
                          "box_unlocked_share_below": e["box_unlocked"]["share_below"], "G2_box_clean_minus_unlocked": g2,
                          "box_lpips": ET.boot_ci([r["vis"]["box"]["lpips"] for r in R_], B), "box_ssim": ET.boot_ci([r["vis"]["box"]["ssim"] for r in R_], B),
                          "whole_lpips": ET.boot_ci([r["vis"]["whole"]["lpips"] for r in R_], B), "box_psnr": ET.boot_ci([r["vis"]["box"]["psnr"] for r in R_], B),
                          "share_box_lpips_gt_0.05": ET.boot_ci([r["vis"]["box"]["lpips"] > 0.05 for r in R_], B),
                          "share_box_lpips_gt_0.10": ET.boot_ci([r["vis"]["box"]["lpips"] > 0.10 for r in R_], B),
                          "latent_vs_band": ratio}
        for sc in res["edits"].values():
            for m in sc.values():
                m.pop("_per_face_below", None)
        out = {"format": "keyed-cloak-dec17-eval/v1", "variant": vname, "spec": CK.VARIANTS[vname], "set": a.set, "dry_run": a.dry_run,
               "thresholds": thr, "results": res, "faces": recs, "edits": edits, "seconds": round(time.time() - T0)}
        json.dump(out, open(os.path.join(a.work, f"eval_{a.set}_{vname}.json"), "w"), indent=1)
        p = res["pooled"]
        print(f"[{vname}] G1 {p['G1_cloak_share_below']['mean']:.3f} {p['G1_cloak_share_below']['ci95']} clean {p['clean_share_below']['mean']:.3f} "
              f"G2 {p['G2_box_clean_minus_unlocked']['mean']:+.4f} {p['G2_box_clean_minus_unlocked']['ci95']} boxLPIPS {p['box_lpips']['mean']:.3f} "
              f"SSIM {p['box_ssim']['mean']:.3f} latent j {p['latent_vs_band']['j']['ratio']:.2f} j2 {p['latent_vs_band']['j2']['ratio']:.2f}", flush=True)


# ---------------------------------------------------------------- adaptive purifier
def cmd_purifier(a):
    import adaptive as AD
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    C = CK.Cloak(a.variant, dev, a.work); assert C.A is not None
    S_ = DS.sets(a.sfhq_root, a.ffhq_root, a.kill_faces, a.dry_run)
    S = 128 if a.dry_run else 512; Cc = 64 if a.dry_run else AD.CROP
    BATCH = 4 if a.dry_run else AD.BATCH; STEPS = a.steps or (30 if a.dry_run else AD.STEPS); CAP = a.cap_hours
    T0 = time.time(); torch.manual_seed(1234)
    tr = S_["amp_train"]; train8 = np.stack(list(POOL.map(lambda f: ET.square(f, S), tr)))
    with torch.no_grad():
        grids = None
        if C.v["mask"]:
            grids = torch.cat([C.gain_grid(torch.tensor(train8[i:i + 64], device=dev).permute(0, 3, 1, 2).float() / 127.5 - 1)
                               for i in range(0, len(train8), 64)])
    print(f"{len(train8)} training faces loaded in {time.time() - T0:.0f} s", flush=True)
    drng = np.random.default_rng(77); krng = np.random.default_rng(4040)
    R = C.CELL * 2   # canvas margin (>= wave radius for both banks)

    def batch():
        idx = drng.integers(0, len(train8), BATCH)
        oy = drng.integers(0, (S - Cc) // 16 + 1, BATCH) * 16; ox = drng.integers(0, (S - Cc) // 16 + 1, BATCH) * 16
        flip = drng.random(BATCH) < 0.5; cl = drng.random(BATCH) < AD.P_CLOAK
        x8 = np.stack([train8[i][y:y + Cc, xx:xx + Cc] for i, y, xx in zip(idx, oy, ox)])
        x = torch.tensor(x8, device=dev).permute(0, 3, 1, 2).float() / 127.5 - 1
        with torch.no_grad():
            Gs = Cc + 2 * R
            fld = C.fields(C.random_layouts(BATCH, Gs, krng), Gs)[:, :, R:R + Cc, R:R + Cc]
            if grids is not None:
                gfull = C.gain_up(grids[torch.tensor(idx, device=dev)], S, S)
                g = torch.stack([gfull[j, :, y:y + Cc, xx:xx + Cc] for j, (y, xx) in enumerate(zip(oy, ox))])
            else:
                g = 1.0
            d = C.delta(fld, g) * torch.tensor(cl, device=dev, dtype=torch.float32)[:, None, None, None]
            xin8 = ((x + d).clamp(-1, 1) + 1).mul(127.5).round().byte().permute(0, 2, 3, 1).cpu().numpy()
        j = np.stack(jpeg_batch(list(xin8)))
        xin = torch.tensor(j, device=dev).permute(0, 3, 1, 2).float() / 127.5 - 1
        fl = torch.tensor(flip, device=dev)[:, None, None, None]
        return torch.where(fl, xin.flip(-1), xin), torch.where(fl, x.flip(-1), x)

    net = AD.UNet().to(dev)
    opt = torch.optim.Adam(net.parameters(), lr=AD.LR)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, STEPS, eta_min=1e-6)
    use_amp = dev == "cuda"; scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    t_train = time.time(); step = 0; stop = "steps"; log = []; run = 0.0
    while step < STEPS:
        if time.time() - t_train > CAP * 3600:
            stop = "time cap"; break
        xin, xt = batch()
        with torch.autocast("cuda", enabled=use_amp):
            loss = F.l1_loss(net(xin).float(), xt)
        opt.zero_grad(set_to_none=True); scaler.scale(loss).backward(); scaler.step(opt); scaler.update(); sched.step()
        step += 1; run += float(loss)
        if step % 1000 == 0:
            log.append({"step": step, "loss": run / 1000, "sec": round(time.time() - t_train)}); run = 0.0
            print(log[-1], flush=True)
    train_s = time.time() - t_train
    torch.save(net.state_dict(), os.path.join(a.work, f"purifier_{a.set}_{a.variant}.pt"))
    print(f"purifier stopped ({stop}) at step {step}, {train_s:.0f} s", flush=True)
    net.eval()

    @torch.no_grad()
    def purify(imgs):
        out = []
        for a8 in imgs:
            xx = torch.tensor(np.ascontiguousarray(a8), device=dev).permute(2, 0, 1)[None].float() / 127.5 - 1
            with torch.autocast("cuda", enabled=use_amp):
                y = net(xx)
            out.append(ET.to8(y[0].float()))
        return out

    faces = faces_for(a, S_); thr = load_thr(a)
    fid = ET.FaceID(dev, a.dry_run); edit = ET.load_editor("img2img", dev, a.dry_run)
    rng = np.random.default_rng(1717); edits, recs = [], []
    tries = 1 if a.dry_run else 2; B = 200 if a.dry_run else 2000
    ARMS = ("clean", "cloak", "apur_clean", "apur_cloak")
    for i, (ds, f) in enumerate(faces):
        pkey = bytes(rng.integers(0, 256, 32, dtype=np.uint8).tolist())          # same keys as eval
        x8 = ET.square(f, S); ref, box = fid.embed(x8), fid.box(x8)
        if ref is None or box is None:
            continue
        x = ET.from8(x8, dev)
        with torch.no_grad():
            d, _ = C.delta_for(x, pkey)
        ck8 = ET.to8(x + d)
        cj, kj = jpeg_batch([x8, ck8])
        pc, pk = purify([cj, kj])
        ins = {"clean": cj, "cloak": kj, "apur_clean": pc, "apur_cloak": pk}
        sig = np.linalg.norm(kj.astype(float) - cj)
        recs.append({"ds": ds, "file": os.path.basename(f), "cloak_signal_left": float(np.linalg.norm(pk.astype(float) - pc) / max(sig, 1e-9)),
                     "psnr_to_original": {k: psnr(v, x8) for k, v in ins.items()}})
        prompt = ET.PROMPTS["img2img"][i % len(ET.PROMPTS["img2img"])]
        for k in range(tries):
            outs, _ = edit([ins[k_] for k_ in ARMS], prompt, 1717 * 1000 + i * 10 + k)
            for arm, o in zip(ARMS, outs):
                edits.append({"ds": ds, "face": i, "try": k, "arm": arm, "sim": embed_sim(fid, o, ref)})
        if i == 0 and a.examples:
            Image.fromarray(np.concatenate([np.concatenate([ins[k_] for k_ in ARMS], 1), np.concatenate(outs, 1)], 0)).resize((768, 384)).save(
                os.path.join(a.work, f"pur_examples_{a.variant}.jpg"), quality=90)
    res = {"edits": summarize(edits, ARMS, thr, B)}
    for scope in ("sfhq", "ffhq", "pooled"):
        if scope not in res["edits"]:
            continue
        e = res["edits"][scope]["vggface2"]
        R_ = [r for r in recs if scope == "pooled" or r["ds"] == scope]
        res[scope] = {"apur_cloak_share_below": e["apur_cloak"]["share_below"], "apur_clean_share_below": e["apur_clean"]["share_below"],
                      "cloak_share_below": e["cloak"]["share_below"], "clean_share_below": e["clean"]["share_below"],
                      "G1_apur_meaningful": bool(e["apur_clean"]["share_below"]["mean"] <= 0.5),
                      "G1_apur_pass": bool(e["apur_clean"]["share_below"]["mean"] <= 0.5 and e["apur_cloak"]["share_below"]["ci95"][0] >= 0.5),
                      "cloak_signal_left": ET.boot_ci([r["cloak_signal_left"] for r in R_], B)}
    for sc in res["edits"].values():
        for m in sc.values():
            m.pop("_per_face_below", None); m.pop("_per_face_sim", None)
    out = {"format": "keyed-cloak-dec17-purifier/v1", "variant": a.variant, "set": a.set, "dry_run": a.dry_run,
           "purifier": {"steps_done": step, "stopped_by": stop, "train_seconds": round(train_s), "batch": BATCH, "crop": Cc,
                        "max_steps": STEPS, "cap_hours": CAP, "n_train_faces": len(train8), "log": log},
           "results": res, "faces": recs, "edits": edits, "seconds": round(time.time() - T0)}
    json.dump(out, open(os.path.join(a.work, f"purifier_{a.set}_{a.variant}.json"), "w"), indent=1)
    p = res["pooled"]
    print(f"[{a.variant}] purified cloak below {p['apur_cloak_share_below']['mean']:.3f} {p['apur_cloak_share_below']['ci95']}, "
          f"purified clean {p['apur_clean_share_below']['mean']:.3f}, signal left {p['cloak_signal_left']['mean']:.3f}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("thresholds", "train", "eval", "purifier"))
    ap.add_argument("--sfhq-root", required=True)
    ap.add_argument("--ffhq-root", required=True)
    ap.add_argument("--kill-faces", default="kill_faces_used.txt")
    ap.add_argument("--work", default=".")
    ap.add_argument("--set", default="tune", choices=("tune", "confirm"))
    ap.add_argument("--variant", default="V0_base8")
    ap.add_argument("--variants", default=",".join(CK.VARIANTS))
    ap.add_argument("--n-faces", type=int, default=0, help="per dataset; 0 = all of the set")
    ap.add_argument("--steps", type=int, default=0)
    ap.add_argument("--cap-hours", type=float, default=2.5)
    ap.add_argument("--v14-purifier", default="adaptive_purifier.pt")
    ap.add_argument("--examples", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    os.makedirs(a.work, exist_ok=True)
    {"thresholds": cmd_thresholds, "train": cmd_train, "eval": cmd_eval, "purifier": cmd_purifier}[a.cmd](a)


if __name__ == "__main__":
    main()
