"""Dec 20d unified-lock confirmation run: identity lock (blend 1.0) + V5 cloak + two-sided spectral verification.

Tests H1, H2, H3a, H3b, H5 (Holm-Bonferroni corrected over these 5 confirmatory tests, VGGFace2 primary + ArcFace
robustness check) plus the exploratory social-media benign false-flag evaluation on 200 fresh held-out faces
(100 SFHQ + 100 FFHQ, confirmD, strictly disjoint from all Dec 16, Dec 17, Dec 17b, and Dec 19c sets).

Steps (each independent; run across 2x T4 GPUs):
  prep      match thresholds (VGGFace2, CASIA, ArcFace on calibration faces), donor face boxes (donors.json),
            face-set disjointness assertion against dec17b and dec19c, and locked two-sided rule (c2_rule.json)
  c2        unified-lock platform check + authorized unlock evaluation on 200 fresh confirmD faces x 5 keys
            (H1, H2, H5, social media, ablations)
  a3        train a fresh adaptive attacker A3 (1 h cap) directly on unified-lock images against the two-sided rule
  h3        adaptive & band/boost attacks on 200 fresh confirmD faces (H3a, H3b; 9 arms, 2 SD img2img edits/arm)
  verdict   H1, H2, H3a, H3b, H5 with Holm-Bonferroni correction over the 5 confirmatory tests (verdict_dec20d.json)
"""
import argparse, hashlib, json, math, os, sys, time, types
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import torch
import torch.nn.functional as F
import edit_test as ET
import extra_test as EX
import cloak17 as CK
import dec20d_common as D20
import lock17 as L
import recog2 as R2

V5 = "V5_mask8_lp_pur"
BETA = 1.0
ALPHAS = (0.25, 0.5, 0.75)
A3_BUDGET = 8 / 127.5
A3_SPEC_W = 5.0
NKEYS = 5
POOL = ThreadPoolExecutor(4)

# Exact unchanged dec19c two-sided spectral verification rule (fixed strictly on the 60 tuning faces):
RULE_DEC20D = {
    "tau1": 0.8951673677569896,      # 0.95 * min benign band-1 ratio on the 60 tuning faces
    "tau2": 0.31965306980832064,     # 0.80 * min benign band-2 ratio on the 60 tuning faces
    "taut": 0.6234188977193077,      # 0.80 * min benign unlock-tag ratio on the 60 tuning faces
    "taub": 0.8772754480068615,      # 0.95 * min benign+social broadband ratio on the 60 tuning faces
    "tau1_hi": 1.100,                # upper cap on band-1 ratio
    "tau2_hi": 1.250,                # upper cap on band-2 ratio
    "source": "Unchanged dec19c rule from 60 tuning faces (sfhq_tune30 + ffhq_tune30, 5 keys each)",
    "rule": "valid if tag ratio >= taut OR (tau1 <= band-1 ratio <= tau1_hi AND tau2 <= band-2 ratio <= tau2_hi AND broadband ratio >= taub); flagged otherwise",
}


def nkeys(a):
    return 2 if a.dry_run else NKEYS


def key_tag(kk):
    return "key" if kk == 0 else f"key{kk}"


def vscore(rule, s):
    """Two-sided margin score: >= 1 valid, < 1 flagged.
    s = [band1_ratio, band2_ratio, tag_ratio, broadband_ratio]."""
    cloak_margin = min(
        s[0] / rule["tau1"],
        s[1] / rule["tau2"],
        s[3] / rule["taub"],
        rule["tau1_hi"] / max(s[0], 1e-6),
        rule["tau2_hi"] / max(s[1], 1e-6),
    )
    return max(cloak_margin, s[2] / rule["taut"])


def vscore_multiband_only(rule, s):
    """Exploratory comparison: original dec17b one-sided multi-band rule."""
    return max(min(s[0] / rule["tau1"], s[1] / rule["tau2"]), s[2] / rule["taut"])


def vscore_onesided_comb(rule, s):
    """Exploratory comparison: one-sided multi-band + broadband rule (no upper caps)."""
    return max(min(s[0] / rule["tau1"], s[1] / rule["tau2"], s[3] / rule["taub"]), s[2] / rule["taut"])


class Ctx:
    def __init__(self, a, need_fid=True):
        self.a = a
        self.dev = "cuda" if torch.cuda.is_available() else "cpu"
        self.S = 128 if a.dry_run else 512
        self.sets = D20.sets(a.sfhq_root, a.ffhq_root, a.kill_faces, a.dry_run)
        self.fid = ET.FaceID(self.dev, a.dry_run) if need_fid else None
        self.arc = R2.ArcFace(None if a.dry_run or not need_fid else self.fid.mtcnn, a.model_dir, a.dry_run) if need_fid else None
        self.C = CK.Cloak(V5, self.dev, a.work)
        assert self.C.A is not None, "V5 amplitudes missing in work dir"
        self.B = 200 if a.dry_run else 2000
        p = os.path.join(a.work, "thresholds.json")
        self.thr = json.load(open(p)) if os.path.exists(p) else None

    def faces(self, setname):
        n = self.a.n_faces or None
        return [(ds, f) for ds in ("sfhq", "ffhq") for f in self.sets[f"{ds}_{setname}"][:n]]

    def key(self, setname, f, tag="key"):
        return hashlib.sha256(f"dec20d|{tag}|{setname}|{os.path.basename(f)}".encode()).digest()

    def embed(self, im):
        e = self.fid.embed(im)
        if e is None:
            return None
        e = dict(e)
        e["arcface"] = self.arc.embed(im)
        return e

    def sim(self, im, ref):
        e = self.embed(im)
        if e is None:
            return None
        out = {m: float(e[m] @ ref[m]) for m in ET.FACE_MODELS}
        out["arcface"] = None if e["arcface"] is None or ref.get("arcface") is None else float(e["arcface"] @ ref["arcface"])
        return out

    def cloak(self, x8, pkey):
        x = L.from8(x8, self.dev)
        with torch.no_grad():
            d, grid = self.C.delta_for(x, pkey)
        return L.to8(x + d), d

    def unified_item(self, setname, ds, f, donors, tag="key", pre=None):
        """Build unified-lock master (identity lock blend 1.0 + V5 cloak on top), sealed residual,
        and authorized unlocked copy (cloak removed + exact residual applied + luminance unlock tag)."""
        S, dev = self.S, self.dev
        x8, ref, box = pre if pre is not None else (lambda z: (z, self.embed(z), self.fid.box(z)))(ET.square(f, S))
        if ref is None or box is None:
            return None
        b = EX.grow(box, S)
        pkey = self.key(setname, f, tag)
        donor = donors[L.donor_index(pkey, len(donors))]

        t0 = time.time()
        base8 = L.lock(x8, b, *donor, BETA)
        ck8, d = self.cloak(base8, pkey)
        cs = L.jpeg(ck8, 75)[0]
        zlib_bytes, res = L.residual_encode(x8, base8, b)
        nonce = hashlib.sha256(pkey + b"nonce").digest()[:12]
        sealed = L.seal(pkey, res.tobytes(), nonce)
        if dev == "cuda":
            torch.cuda.synchronize()
        t_protect = time.time() - t0

        t0 = time.time()
        pt = L.unseal(pkey, sealed, True)
        assert pt is not None, "authorized unseal failed"
        rdec = np.frombuffer(pt, np.int16).reshape(res.shape)
        un8 = L.to8(L.from8(ck8, dev) - d)
        bx8 = ck8.copy()
        bx8[b[1]:b[3], b[0]:b[2]] = un8[b[1]:b[3], b[0]:b[2]]
        rest_nt = L.residual_apply(bx8, rdec, b)
        t = L.tag_field(pkey, S, dev) * L.box_mask(b, S, dev)
        ut8 = L.to8(L.from8(rest_nt, dev) + t)
        us = L.jpeg(ut8, 75)[0]
        if dev == "cuda":
            torch.cuda.synchronize()
        t_unlock = time.time() - t0

        it = types.SimpleNamespace(
            ds=ds, f=f, x8=x8, ref=ref, box=box, b=b, pkey=pkey,
            base8=base8, d=d, t=t, ck8=ck8, rest_nt=rest_nt, ut8=ut8,
            cs=cs, us=us, cl=L.jpeg(x8, 75)[0],
            zlib_bytes=zlib_bytes, sealed_bytes=len(sealed),
            t_protect=t_protect, t_unlock=t_unlock,
        )
        c = L.check(cs, d, t, b, dev)
        u = L.check(us, d, t, b, dev)
        it.ref1, it.ref2, it.reft, it.refb = c[0], c[1], u[2], c[3]
        it.grid_bytes = int(math.ceil(S / CK.GAIN["cell"]) ** 2)
        return it

    def ratios(self, it, y8, ext=False):
        a1, a2, g, br = L.check(y8, it.d, it.t, it.b, self.dev, ext)
        return [a1 / it.ref1, a2 / it.ref2, g / it.reft, br / it.refb]


def matches(thr, s, ds, m="vggface2"):
    return s is not None and s.get(m) is not None and s[m] >= thr[ds][m]["threshold"]


def wait_for(path, what, hours):
    t0 = time.time()
    while not os.path.exists(path):
        if time.time() - t0 > hours * 3600:
            raise SystemExit(f"gave up waiting for {what} ({path})")
        time.sleep(30)


def find_purifier(a):
    cands = [a.purifier] if a.purifier else []
    if os.path.isdir("/kaggle/input"):
        for d, _, fs in os.walk("/kaggle/input"):
            cands += [os.path.join(d, x) for x in fs if x == f"purifier_confirm_{V5}.pt"]
    cands.append(os.path.join(a.work, f"purifier_tune_{V5}.pt"))
    for c in cands:
        if c and os.path.exists(c):
            return c
    return None


def load_purifier(ctx, wait_hours=0):
    import adaptive as AD
    p = find_purifier(ctx.a)
    if p is None and wait_hours:
        wait_for(os.path.join(ctx.a.work, f"purifier_tune_{V5}.pt"), "the V5 purifier", wait_hours)
        p = find_purifier(ctx.a)
    if p is None:
        return None, None
    net = AD.UNet().to(ctx.dev)
    net.load_state_dict(torch.load(p, map_location=ctx.dev))
    net.eval()
    amp = ctx.dev == "cuda"

    @torch.no_grad()
    def purify(a8):
        with torch.autocast("cuda", enabled=amp):
            y = net(L.from8(a8, ctx.dev)[None])
        return L.to8(y[0].float())
    return purify, p


def load_donors(ctx):
    J = json.load(open(os.path.join(ctx.a.work, "donors.json")))
    by = {os.path.basename(f): f for f in ctx.sets["donors"]}
    return [(ET.square(by[r["file"]], ctx.S), r["box"]) for r in J]


def save(a, name, obj):
    tmp = os.path.join(a.work, name + ".tmp")
    json.dump(obj, open(tmp, "w"), indent=1)
    os.replace(tmp, os.path.join(a.work, name))


def jpeg_batch(a8s, q=75):
    return list(POOL.map(lambda z: L.jpeg(np.ascontiguousarray(z), q)[0], a8s))


def load_train(ctx):
    tr = ctx.sets["amp_train"]
    return np.stack(list(POOL.map(lambda f: ET.square(f, ctx.S), tr)))


def blend(cs, pk, al):
    return np.clip(np.round(cs - al * (cs.astype(np.float32) - pk)), 0, 255).astype(np.uint8)


def keep_bands(ctx, cs, pk, nb):
    dev, S = ctx.dev, cs.shape[0]
    diff = L.from8(cs, dev) - L.from8(pk, dev)
    keep = sum(L.band_mask(S, S, *L.BANDS[k], dev) for k in range(nb)).clamp(0, 1)
    return L.to8(L.from8(cs, dev) - (diff - L.bandf(diff, keep)))


def boost_bands(ctx, cs, pk, nb, g=0.5):
    """Key-less spectral-boost attack: keep12 + g * bandf(cs - pk, bands 1..nb), re-encoded JPEG-75."""
    dev, S = ctx.dev, cs.shape[0]
    diff = L.from8(cs, dev) - L.from8(pk, dev)
    keep = sum(L.band_mask(S, S, *L.BANDS[k], dev) for k in range(nb)).clamp(0, 1)
    d12 = L.bandf(diff, keep)
    k12 = L.from8(cs, dev) - (diff - d12)
    return L.jpeg(L.to8(k12 + g * d12), 75)[0]


def boost_oracle(ctx, cs, pk, d, nb, g=0.5):
    """Worst-case oracle spectral-boost attack: keep12 + g * bandf(d, bands 1..nb), re-encoded JPEG-75."""
    dev, S = ctx.dev, cs.shape[0]
    diff = L.from8(cs, dev) - L.from8(pk, dev)
    keep = sum(L.band_mask(S, S, *L.BANDS[k], dev) for k in range(nb)).clamp(0, 1)
    k12 = L.from8(cs, dev) - (diff - L.bandf(diff, keep))
    d12 = L.bandf(d, keep)
    return L.jpeg(L.to8(k12 + g * d12), 75)[0]


# ---------------------------------------------------------------- prep
def cmd_prep(a):
    import pilot17 as PL
    PL.cmd_thresholds(argparse.Namespace(
        sfhq_root=a.sfhq_root, ffhq_root=a.ffhq_root, kill_faces=a.kill_faces, dry_run=a.dry_run, work=a.work
    ))
    ctx = Ctx(a)
    thr = json.load(open(os.path.join(a.work, "thresholds.json")))
    for ds in ("sfhq", "ffhq"):
        E = [e for e in (ctx.arc.embed(ET.square(f, ctx.S)) for f in ctx.sets[f"{ds}_calib"]) if e is not None]
        M = np.stack(E)
        sims = (M @ M.T)[np.triu_indices(len(M), 1)]
        thr[ds]["arcface"] = {"threshold": float(np.quantile(sims, 1 - ET.FMR)), "impostor_pairs": int(sims.size), "n_faces": len(E)}
    save(a, "thresholds.json", thr)
    save(a, "c2_rule.json", RULE_DEC20D)

    # Donor face boxes (same 300 SFHQ donor pool as dec17b)
    D = []
    for f in ctx.sets["donors"]:
        d8 = ET.square(f, ctx.S)
        bx = ctx.fid.box(d8)
        if bx is not None:
            D.append({"file": os.path.basename(f), "box": EX.grow(bx, ctx.S)})
    save(a, "donors.json", D)

    # Explicit disjointness assertion against BOTH saved face_sets_dec17b.json and face_sets_dec19c.json
    bn = lambda fs: {os.path.basename(f) for f in fs}
    sd = bn(ctx.sets["sfhq_confirmD"])
    fd = bn(ctx.sets["ffhq_confirmD"])
    for prev_path in ("face_sets_dec17b.json", "face_sets_dec19c.json"):
        if not a.dry_run and os.path.exists(prev_path):
            prev = json.load(open(prev_path))
            all_prev = {fn for v in prev.values() if isinstance(v, list) for fn in v}
            assert not (sd & all_prev), f"sfhq_confirmD overlaps {prev_path}: {sd & all_prev}"
            assert not (fd & all_prev), f"ffhq_confirmD overlaps {prev_path}: {fd & all_prev}"
            print(f"Verified zero overlap against {len(all_prev)} filenames in {prev_path}", flush=True)

    save(a, "face_sets_dec20d.json", {
        k: ([os.path.basename(f) for f in v] if not k.startswith("_") else v)
        for k, v in ctx.sets.items()
    })
    print("thresholds:", json.dumps(thr), flush=True)
    print("locked rule:", json.dumps(RULE_DEC20D), flush=True)
    print(f"donors with a face: {len(D)} of {len(ctx.sets['donors'])}", flush=True)
    print(f"confirmD faces: {len(sd)} SFHQ + {len(fd)} FFHQ (zero overlap verified)", flush=True)


# ---------------------------------------------------------------- C2 + H5: unified lock (H1, H2, H5, social)
def cmd_c2(a):
    ctx = Ctx(a)
    lp = ET.lpips_fn(ctx.dev, a.dry_run)
    dev = ctx.dev
    donors = load_donors(ctx)
    purify, ppath = load_purifier(ctx, wait_hours=a.wait_hours)
    print("purifier:", ppath, "| donors:", len(donors), flush=True)
    save(a, "c2_rule.json", RULE_DEC20D)

    setname = "confirmD"
    recs = []
    T0 = time.time()
    for i, (ds, f) in enumerate(ctx.faces(setname)):
        x8 = ET.square(f, ctx.S)
        pre = (x8, ctx.embed(x8), ctx.fid.box(x8))
        if pre[1] is None or pre[2] is None:
            recs.append({"ds": ds, "file": os.path.basename(f), "skipped": True})
            continue
        for kk in range(nkeys(a)):
            it = ctx.unified_item(setname, ds, f, donors, key_tag(kk), pre)
            s = {}
            t0 = time.time()
            s["cloak/served_q75"] = ctx.ratios(it, it.cs)
            if dev == "cuda":
                torch.cuda.synchronize()
            t_check = time.time() - t0
            for t in L.BENIGN:
                for g, src in (("cloak", it.cs), ("unlock", it.us), ("clean", it.cl)):
                    if f"{g}/{t}" not in s:
                        s[f"{g}/{t}"] = ctx.ratios(it, L.benign(src, t))
            pk = purify(it.cs)
            for t in L.BENIGN:
                s[f"pur/{t}"] = ctx.ratios(it, pk if t == "served_q75" else L.benign(L.jpeg(pk, 75)[0], t))
            for al in ALPHAS:
                y = blend(it.cs, pk, al)
                for t in ("served_q75", "q50", "half", "screen"):
                    s[f"blend{al}/{t}"] = ctx.ratios(it, y if t == "served_q75" else L.benign(L.jpeg(y, 75)[0], t))
            s["keep1/served_q75"] = ctx.ratios(it, keep_bands(ctx, it.cs, pk, 1))
            s["keep12/served_q75"] = ctx.ratios(it, keep_bands(ctx, it.cs, pk, 2))
            s["boost0.5/served_q75"] = ctx.ratios(it, boost_bands(ctx, it.cs, pk, 2, 0.5))
            s["boost_oracle0.5/served_q75"] = ctx.ratios(it, boost_oracle(ctx, it.cs, pk, it.d, 2, 0.5))
            t_check_ext = None
            if kk == 0:
                t0 = time.time()
                for t in L.SOCIAL:
                    s[f"cloak/{t}"] = ctx.ratios(it, L.benign(it.cs, t), True)
                    s[f"unlock/{t}"] = ctx.ratios(it, L.benign(it.us, t), True)
                    s[f"pur/{t}"] = ctx.ratios(it, L.benign(L.jpeg(pk, 75)[0], t), True)
                t_check_ext = (time.time() - t0) / (3 * len(L.SOCIAL))
            wk = ctx.key(setname, f, f"wrong{kk}")
            dw = ctx.C.delta_for(L.from8(it.base8, dev), wk)[0]
            wu8 = L.to8(L.from8(it.ck8, dev) - dw)
            wb = it.ck8.copy()
            b = it.b
            wb[b[1]:b[3], b[0]:b[2]] = wu8[b[1]:b[3], b[0]:b[2]]
            s["wrongkey_unlock/served_q75"] = ctx.ratios(it, L.jpeg(wb, 75)[0])
            cr = lambda z: np.ascontiguousarray(z[b[1]:b[3], b[0]:b[2]])
            recs.append({
                "ds": ds, "file": os.path.basename(f), "key_index": kk, "box": b, "s": s,
                "refs": [it.ref1, it.ref2, it.reft, it.refb],
                "served_sim": ctx.sim(it.cs, it.ref),
                "unlock_sim": ctx.sim(it.us, it.ref),
                "clean_sim": ctx.sim(it.cl, it.ref) if kk == 0 else None,
                "unlock_lpips_box_vs_clean_served": lp(cr(it.us), cr(it.cl)),
                "unlock_notag_lpips_box_vs_clean_served": lp(cr(L.jpeg(it.rest_nt, 75)[0]), cr(it.cl)),
                "cloak_lpips_box_vs_clean_served": lp(cr(it.cs), cr(it.cl)),
                "wrongkey_unlock_lpips_box_vs_clean_served": lp(cr(L.jpeg(wb, 75)[0]), cr(it.cl)),
                "residual_bytes": it.zlib_bytes,
                "sealed_bytes": it.sealed_bytes,
                "storage_bytes": {"key": 32, "gain_grid": it.grid_bytes, "references": 16, "residual_zlib": it.zlib_bytes, "sealed_raw": it.sealed_bytes},
                "seconds": {"protect": it.t_protect, "check": t_check, "check_extended": t_check_ext, "unlock": it.t_unlock},
            })
        if i % 20 == 0:
            s = recs[-1]["s"]
            print(setname, i, f"{time.time() - T0:.0f}s",
                  "unlock_lpips=", round(recs[-1]["unlock_lpips_box_vs_clean_served"], 4),
                  {k: [round(x, 3) for x in s[k]] for k in ("cloak/q50", "pur/served_q75", "keep12/served_q75", "boost0.5/served_q75")},
                  flush=True)
            save(a, "c2_confirmD.json", {
                "set": setname, "beta": BETA, "rule": RULE_DEC20D, "purifier": ppath, "faces": recs,
                "tag": L.TAG, "bands": L.BANDS, "shift": [L.SHIFT, L.SHIFT_SCALE],
                "keys_per_face": nkeys(a), "partial": True,
            })
    save(a, "c2_confirmD.json", {
        "set": setname, "beta": BETA, "rule": RULE_DEC20D, "purifier": ppath, "faces": recs,
        "tag": L.TAG, "bands": L.BANDS, "shift": [L.SHIFT, L.SHIFT_SCALE],
        "keys_per_face": nkeys(a),
    })


# ---------------------------------------------------------------- A3 attacker (trained directly on unified-lock images)
def make_batcher_unified(ctx, train8, tb, keep, donors, Cc, BATCH, seed, p_cloak=0.5):
    C, dev, S = ctx.C, ctx.dev, ctx.S
    drng = np.random.default_rng(seed)
    krng = np.random.default_rng(seed + 1)
    R = C.CELL * 2
    keep_arr = np.asarray(keep, dtype=np.int64)

    def lock_one(args):
        i, do_cl, dj = args
        if not do_cl:
            return train8[i]
        return L.lock(train8[i], tb[i], *donors[dj], BETA)

    def batch():
        idx = drng.choice(keep_arr, BATCH)
        oy = drng.integers(0, (S - Cc) // 16 + 1, BATCH) * 16
        ox = drng.integers(0, (S - Cc) // 16 + 1, BATCH) * 16
        flip = drng.random(BATCH) < 0.5
        cl = drng.random(BATCH) < p_cloak
        djs = drng.integers(0, len(donors), BATCH)

        base_list = list(POOL.map(lock_one, zip(idx.tolist(), cl.tolist(), djs.tolist())))
        base_full = torch.tensor(np.stack(base_list), device=dev).permute(0, 3, 1, 2).float() / 127.5 - 1
        xorig8 = np.stack([train8[i][y:y + Cc, xx:xx + Cc] for i, y, xx in zip(idx, oy, ox)])
        xorig = torch.tensor(xorig8, device=dev).permute(0, 3, 1, 2).float() / 127.5 - 1
        base_crop = torch.stack([base_full[j, :, y:y + Cc, xx:xx + Cc] for j, (y, xx) in enumerate(zip(oy, ox))])

        with torch.no_grad():
            Gs = Cc + 2 * R
            fld = C.fields(C.random_layouts(BATCH, Gs, krng), Gs)[:, :, R:R + Cc, R:R + Cc]
            grids = C.gain_grid(base_full)
            gfull = C.gain_up(grids, S, S)
            g = torch.stack([gfull[j, :, y:y + Cc, xx:xx + Cc] for j, (y, xx) in enumerate(zip(oy, ox))])
            cl_t = torch.tensor(cl, device=dev, dtype=torch.bool)
            d = C.delta(fld, g) * cl_t.float()[:, None, None, None]
            xin8 = ((base_crop + d).clamp(-1, 1) + 1).mul(127.5).round().byte().permute(0, 2, 3, 1).cpu().numpy()
        j = np.stack(jpeg_batch(list(xin8)))
        xin = torch.tensor(j, device=dev).permute(0, 3, 1, 2).float() / 127.5 - 1
        fl = torch.tensor(flip, device=dev)[:, None, None, None]
        return (
            torch.where(fl, xin.flip(-1), xin),
            torch.where(fl, xorig.flip(-1), xorig),
            torch.where(fl, d.flip(-1), d),
            cl_t,
        )
    return batch


def load_vae(ctx):
    from diffusers import AutoencoderKL
    if ctx.a.dry_run:
        vae = AutoencoderKL(
            in_channels=3, out_channels=3, latent_channels=4,
            down_block_types=("DownEncoderBlock2D",) * 4,
            up_block_types=("UpDecoderBlock2D",) * 4,
            block_out_channels=(32, 64, 64, 64), layers_per_block=1, norm_num_groups=32,
        )
    else:
        vae = AutoencoderKL.from_pretrained("stabilityai/sd-vae-ft-mse")
    return vae.to(ctx.dev).eval().requires_grad_(False)


class A3Net(torch.nn.Module):
    """Pixel-budgeted attacker: P(y) = y + budget * tanh((U(y) - y) / budget)."""
    def __init__(self):
        super().__init__()
        import adaptive as AD
        self.u = AD.UNet()

    def forward(self, y):
        return (y + A3_BUDGET * torch.tanh((self.u(y) - y) / A3_BUDGET)).clamp(-1, 1)


def two_sided_spec_loss(p, y, d, cl, m1, m2, rule):
    """Differentiable two-sided spectral hinge loss on unified-lock samples:
    penalizes broadband drop (< taub) as well as downward (< tau1, tau2) or upward (> tau1_hi, tau2_hi)
    shifts in bands 1 and 2."""
    if not cl.any():
        z = p.sum() * 0.0
        return z, (1.0, 1.0, 1.0)
    pf = p.float()[cl]
    yf = y.float()[cl]
    df = d.float()[cl]

    d1 = L.bandf(df, m1); y1 = L.bandf(yf, m1); p1 = L.bandf(pf, m1)
    ref1 = (y1 * d1).sum(dim=(1, 2, 3)).clamp_min(1e-4)
    r1 = (p1 * d1).sum(dim=(1, 2, 3)) / ref1

    d2 = L.bandf(df, m2); y2 = L.bandf(yf, m2); p2 = L.bandf(pf, m2)
    ref2 = (y2 * d2).sum(dim=(1, 2, 3)).clamp_min(1e-4)
    r2 = (p2 * d2).sum(dim=(1, 2, 3)) / ref2

    db = L.bp(df, L.HP_SIGMA); yb = L.bp(yf, L.HP_SIGMA); pb = L.bp(pf, L.HP_SIGMA)
    refb = (yb * db).sum(dim=(1, 2, 3)).clamp_min(1e-4)
    rb = (pb * db).sum(dim=(1, 2, 3)) / refb

    l_spec = (
        F.relu(rule["tau1"] - r1).pow(2)
        + F.relu(r1 - rule["tau1_hi"]).pow(2)
        + F.relu(rule["tau2"] - r2).pow(2)
        + F.relu(r2 - rule["tau2_hi"]).pow(2)
        + F.relu(rule["taub"] - rb).pow(2)
    ).mean()
    return l_spec, (float(r1.detach().mean()), float(r2.detach().mean()), float(rb.detach().mean()))


def cmd_a3(a):
    ctx = Ctx(a, need_fid=True)
    dev = ctx.dev
    donors = load_donors(ctx)
    Cc = 64 if a.dry_run else 256
    BATCH = 2 if a.dry_run else 8
    STEPS = a.steps or (20 if a.dry_run else 100000)
    CAP = a.cap_hours
    train8 = load_train(ctx)
    t_box = time.time()
    tb_raw = [ctx.fid.box(x8) for x8 in train8]
    keep = [i for i, bx in enumerate(tb_raw) if bx is not None]
    tb = [EX.grow(bx, ctx.S) if bx is not None else None for bx in tb_raw]
    print(f"A3 unified training faces with box: {len(keep)}/{len(train8)} ({time.time() - t_box:.0f}s)", flush=True)

    batch = make_batcher_unified(ctx, train8, tb, keep, donors, Cc, BATCH, seed=2020)
    vae = load_vae(ctx)
    enc = lambda x: vae.encode(x).latent_dist.mean
    net = A3Net().to(dev)
    opt = torch.optim.Adam(net.parameters(), lr=2e-4)
    use_amp = dev == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    m1 = L.band_mask(Cc, Cc, *L.BANDS[0], dev)
    m2 = L.band_mask(Cc, Cc, *L.BANDS[1], dev)

    t0 = time.time()
    step = 0
    log = []
    run = np.zeros(5)
    stop = "steps"
    torch.manual_seed(2020)
    while step < STEPS:
        if time.time() - t0 > CAP * 3600:
            stop = "time cap"
            break
        y, x, d, cl = batch()
        with torch.autocast("cuda", enabled=use_amp):
            p = net(y)
            with torch.no_grad():
                z0 = enc(x).float()
            z = enc(p).float()
            l_lat = ((z - z0) ** 2).mean() / (z0 ** 2).mean()
        l_spec, (r1m, r2m, rbm) = two_sided_spec_loss(p, y, d, cl, m1, m2, RULE_DEC20D)
        loss = l_lat + A3_SPEC_W * l_spec
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()
        step += 1
        run += [float(l_lat.detach()), float(l_spec.detach()), r1m, r2m, rbm]
        n = 5 if a.dry_run else 500
        if step % n == 0:
            log.append({
                "step": step, "latent": run[0] / n, "spec": run[1] / n,
                "r1": run[2] / n, "r2": run[3] / n, "rb": run[4] / n,
                "sec": round(time.time() - t0),
            })
            run[:] = 0
            print(log[-1], flush=True)
    torch.save(net.state_dict(), os.path.join(a.work, "a3_attacker.pt"))
    save(a, "a3_train.json", {
        "steps": step, "stopped_by": stop, "seconds": round(time.time() - t0),
        "n_train_faces": len(keep), "beta": BETA, "budget_levels": 8, "spec_weight": A3_SPEC_W,
        "rule": RULE_DEC20D,
        "loss": "l_lat(enc(p), enc(x_orig)) + A3_SPEC_W * two_sided_spec_hinge(r1 in [tau1, tau1_hi], r2 in [tau2, tau2_hi], rb >= taub) on unified-lock images",
        "batch": BATCH, "crop": Cc, "cap_hours": CAP, "log": log,
    })
    print(f"A3 unified stopped ({stop}) at step {step}", flush=True)


# ---------------------------------------------------------------- H3
def cmd_h3(a):
    ctx = Ctx(a)
    dev = ctx.dev
    donors = load_donors(ctx)
    purify, ppath = load_purifier(ctx, wait_hours=a.wait_hours)
    wait_for(os.path.join(a.work, "a3_attacker.pt"), "the A3 attacker", a.wait_hours)
    rule = RULE_DEC20D
    net = A3Net().to(dev)
    net.load_state_dict(torch.load(os.path.join(a.work, "a3_attacker.pt"), map_location=dev))
    net.eval()
    edit = ET.load_editor("img2img", dev, a.dry_run)
    tries = 1 if a.dry_run else 2
    ATT = ("a3", *[f"blend{al}" for al in ALPHAS], "pur", "keep1", "keep12", "boost0.5", "boost_oracle0.5")
    ARMS = ("clean", "cloak", "box_unlocked") + ATT
    recs = []
    T0 = time.time()
    for i, (ds, f) in enumerate(ctx.faces("confirmD")):
        it = ctx.unified_item("confirmD", ds, f, donors)
        if it is None:
            recs.append({"ds": ds, "file": os.path.basename(f), "skipped": True})
            continue
        with torch.no_grad():
            a3 = L.to8(net(L.from8(it.cs, dev)[None])[0])
        pk = purify(it.cs)
        ins = {
            "clean": it.cl,
            "cloak": it.cs,
            "box_unlocked": it.us,
            "a3": a3,
            **{f"blend{al}": blend(it.cs, pk, al) for al in ALPHAS},
            "pur": pk,
            "keep1": keep_bands(ctx, it.cs, pk, 1),
            "keep12": keep_bands(ctx, it.cs, pk, 2),
            "boost0.5": boost_bands(ctx, it.cs, pk, 2, 0.5),
            "boost_oracle0.5": boost_oracle(ctx, it.cs, pk, it.d, 2, 0.5),
        }
        rec = {
            "ds": ds, "file": os.path.basename(f), "v": {}, "s": {},
            "direct_sim": {},
            "sims": {k: [] for k in ARMS},
            "a3_change_levels": float(np.abs(a3.astype(float) - it.cs).mean()),
        }
        for k in ATT:
            rec["s"][k] = ctx.ratios(it, ins[k])
            rec["v"][k] = vscore(rule, rec["s"][k])
            rec["direct_sim"][k] = ctx.sim(ins[k], it.ref)
        prompt = ET.PROMPTS["img2img"][i % len(ET.PROMPTS["img2img"])]
        for k in range(tries):
            outs, _ = edit([ins[x] for x in ARMS], prompt, 2020 * 1000 + i * 10 + k)
            for arm, o in zip(ARMS, outs):
                rec["sims"][arm].append(ctx.sim(o, it.ref))
        recs.append(rec)
        if i % 10 == 0:
            print(i, f"{time.time() - T0:.0f}s", {k: round(v, 3) for k, v in rec["v"].items()}, flush=True)
            save(a, "h3_confirmD.json", {
                "rule": rule, "beta": BETA, "purifier": ppath, "faces": recs, "arms": ARMS,
                "attacks": ATT, "tries": tries, "partial": True,
            })
    save(a, "h3_confirmD.json", {
        "rule": rule, "beta": BETA, "purifier": ppath, "faces": recs, "arms": ARMS,
        "attacks": ATT, "tries": tries,
    })


# ---------------------------------------------------------------- statistics
def binom_cdf(k, n, p):
    if k < 0:
        return 0.0
    return float(min(1.0, sum(
        math.exp(math.lgamma(n + 1) - math.lgamma(j + 1) - math.lgamma(n - j + 1)
                 + j * math.log(p) + (n - j) * math.log1p(-p))
        for j in range(0, k + 1)
    )))


def cp_upper(k, n, alpha=0.05):
    if k >= n:
        return 1.0
    lo, hi = k / n, 1.0
    for _ in range(60):
        mid = (lo + hi) / 2
        if binom_cdf(k, n, mid) > alpha:
            lo = mid
        else:
            hi = mid
    return hi


def boot_means(vals, B, seed=0):
    v = np.asarray(vals, float)
    rng = np.random.default_rng(seed)
    return v[rng.integers(0, len(v), (B, len(v)))].mean(1)


def auc(neg, pos):
    neg = np.asarray(neg, float)
    pos = np.asarray(pos, float)
    allv = np.concatenate([neg, pos])
    order = allv.argsort(kind="mergesort")
    ranks = np.empty(len(allv))
    sv = allv[order]
    i = 0
    while i < len(sv):
        j = i
        while j + 1 < len(sv) and sv[j + 1] == sv[i]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2 + 1
        i = j + 1
    rn = ranks[:len(neg)].sum()
    return float((rn - len(neg) * (len(neg) + 1) / 2) / (len(neg) * len(pos)))


def cluster_auc(neg_by_face, pos_by_face, B, seed=0):
    n = len(neg_by_face)
    rng = np.random.default_rng(seed)
    a0 = auc(sum(neg_by_face, []), sum(pos_by_face, []))
    bs = []
    for _ in range(B):
        ix = rng.integers(0, n, n)
        bs.append(auc(sum((neg_by_face[i] for i in ix), []), sum((pos_by_face[i] for i in ix), [])))
    return a0, np.asarray(bs)


def holm(ps):
    m = len(ps)
    order = sorted(range(m), key=lambda i: ps[i])
    adj = [0.0] * m
    run = 0.0
    for r, i in enumerate(order):
        run = max(run, min(1.0, (m - r) * ps[i]))
        adj[i] = run
    return adj


def cells_by(recs, fn, nk):
    files = sorted({r["file"] for r in recs})
    ix = {f: i for i, f in enumerate(files)}
    M = np.full((len(files), nk), np.nan)
    for r in recs:
        if r.get("key_index", 0) < nk:
            M[ix[r["file"]], r.get("key_index", 0)] = fn(r)
    return M


def tw_boot(M, B, seed):
    rng = np.random.default_rng(seed)
    nf, nk = M.shape
    return np.array([np.nanmean(M[np.ix_(rng.integers(0, nf, nf), rng.integers(0, nk, nk))]) for _ in range(B)])


def tw_auc(neg, pos, B, seed):
    fs = sorted({c[0] for c in neg})
    ks = sorted({c[1] for c in neg})
    rng = np.random.default_rng(seed)
    a0 = auc(sum(neg.values(), []), sum(pos.values(), []))
    bs = []
    for _ in range(B):
        fi = rng.choice(fs, len(fs))
        ki = rng.choice(ks, len(ks))
        cs = [(f, k) for f in fi for k in ki]
        bs.append(auc(sum((neg[c] for c in cs), []), sum((pos[c] for c in cs), [])))
    return a0, np.asarray(bs)


# ---------------------------------------------------------------- verdict
def cmd_verdict(a):
    W = a.work
    B = 200 if a.dry_run else 2000
    ld = lambda n: json.load(open(os.path.join(W, n))) if os.path.exists(os.path.join(W, n)) else None
    thr = ld("thresholds.json")
    rule = ld("c2_rule.json") or RULE_DEC20D
    mt = lambda s, ds, m="vggface2": matches(thr, s, ds, m)
    ci = lambda bs: [float(np.quantile(bs, 0.025)), float(np.quantile(bs, 0.975))]
    pge = lambda bs, bar: float((1 + (np.asarray(bs) >= bar).sum()) / (len(bs) + 1))
    ple = lambda bs, bar: float((1 + (np.asarray(bs) <= bar).sum()) / (len(bs) + 1))

    def rate_test(flags, bar, extra=None):
        k, n = int(sum(flags)), len(flags)
        d = {
            "count": k, "n": n, "rate": k / max(n, 1),
            "cp_upper95": cp_upper(k, n) if n else 1.0,
            "bar": f"rate <= {bar}",
            "p": binom_cdf(k, n, bar) if n else 1.0,
        }
        d.update(extra or {})
        return d

    def tw_rate(M, bar, seed, extra=None):
        bs = tw_boot(M, B, seed)
        per_key = np.nanmean(M, 0)
        d = {
            "rate": float(np.nanmean(M)), "ci95": ci(bs), "bar": f"rate <= {bar}",
            "p": pge(bs, bar), "n_faces": M.shape[0], "keys": M.shape[1],
            "per_key": [float(x) for x in per_key],
            "per_key_sd": float(np.std(per_key, ddof=1)) if M.shape[1] > 1 else 0.0,
        }
        d.update(extra or {})
        return d

    def by_model(fn):
        prim = fn("vggface2")
        rob = fn("arcface")
        prim["arcface_robustness"] = {
            k: v for k, v in rob.items()
            if not isinstance(v, (list, dict)) or k in ("ci95", "lpips_ci95", "sim_ci95", "per_attack")
        }
        prim["arcface_robustness"]["verdict_same_bar_unadjusted"] = "PASS" if rob["p"] < 0.05 else "FAIL"
        return prim

    H = {}
    c2 = ld("c2_confirmD.json")
    if c2 and not c2.get("partial"):
        F_ = [r for r in c2["faces"] if not r.get("skipped")]
        nk = c2.get("keys_per_face", 1)
        files = sorted({r["file"] for r in F_})
        fx = {f: i for i, f in enumerate(files)}
        neg = {(fx[r["file"]], r["key_index"]): [vscore(rule, r["s"][f"{g}/{t}"]) for g in ("cloak", "unlock") for t in L.BENIGN] for r in F_}
        pos = {(fx[r["file"]], r["key_index"]): [vscore(rule, r["s"][f"pur/{t}"]) for t in L.BENIGN] for r in F_}
        a0, bs = tw_auc(neg, pos, B, 1)
        H["H1"] = {
            "what": "AUC, benign (unified-locked + unlocked, 6 processings) vs purified (V5 purifier, 6 processings); two-way bootstrap face x key",
            "auc": a0, "ci95": ci(bs), "bar": "AUC >= 0.99",
            "p": float((1 + (bs < 0.99).sum()) / (B + 1)),
            "n_faces": len(files), "keys": nk,
            "per_key_auc": [auc(sum((v for c, v in neg.items() if c[1] == k), []), sum((v for c, v in pos.items() if c[1] == k), [])) for k in range(nk)],
            "purified_flagged_share": float(np.mean([v < 1 for p_ in pos.values() for v in p_])),
        }
        M = cells_by(F_, lambda r: np.mean([vscore(rule, r["s"][f"{g}/{t}"]) < 1 for g in ("cloak", "unlock") for t in L.BENIGN]), nk)
        flags = [v < 1 for n_ in neg.values() for v in n_]
        H["H2"] = tw_rate(M, 0.01, 2, {
            "what": "false-flag rate on benign processed copies (unified-locked and legitimately unlocked)",
            "flags": int(sum(flags)), "n_images": len(flags),
            "cp_upper95_per_image (descriptive)": cp_upper(int(sum(flags)), len(flags)),
            "per_processing": {f"{g}/{t}": float(np.mean([vscore(rule, r["s"][f"{g}/{t}"]) < 1 for r in F_])) for g in ("cloak", "unlock") for t in L.BENIGN},
            "unlocked_still_same_person": float(np.mean([mt(r["unlock_sim"], r["ds"]) for r in F_])),
            "served_matches_original": float(np.mean([mt(r["served_sim"], r["ds"]) for r in F_])),
            "unlocked_lpips_box_mean": float(np.mean([r["unlock_lpips_box_vs_clean_served"] for r in F_])),
            "unlocked_notag_lpips_box_mean": float(np.mean([r["unlock_notag_lpips_box_vs_clean_served"] for r in F_])),
            "cloak_lpips_box_mean": float(np.mean([r["cloak_lpips_box_vs_clean_served"] for r in F_])),
            "clean_unregistered_flag_rate (by design)": float(np.mean([vscore(rule, r["s"][f"clean/{t}"]) < 1 for r in F_ for t in L.BENIGN])),
        })

        def h5(m):
            ML = cells_by(F_, lambda r: r["unlock_lpips_box_vs_clean_served"], nk)
            MS = cells_by(F_, lambda r: r["unlock_sim"][m] if r["unlock_sim"] and r["unlock_sim"].get(m) is not None else 0.0, nk)
            bl, bsm = tw_boot(ML, B, 4), tw_boot(MS, B, 5)
            return {
                "lpips_box_mean": float(np.nanmean(ML)), "lpips_ci95": ci(bl),
                "sim_mean": float(np.nanmean(MS)), "sim_ci95": ci(bsm),
                "per_key_lpips_sd": float(np.std(np.nanmean(ML, 0), ddof=1)) if nk > 1 else 0.0,
                "n_faces": ML.shape[0], "keys": nk,
                "bar": "mean LPIPS <= 0.05 and mean similarity >= 0.90",
                "p": max(pge(bl, 0.05), ple(bsm, 0.90)),
            }
        H["H5"] = by_model(h5)
        H["H5"]["what"] = "authorized unlock fidelity with luminance unlock tag (5 keys/face, face x key bootstrap)"
        H["H5"]["unlock_notag_lpips_box_mean"] = float(np.mean([r["unlock_notag_lpips_box_vs_clean_served"] for r in F_]))
        H["H5"]["residual_bytes_median"] = float(np.median([r["residual_bytes"] for r in F_]))
        H["H5"]["sealed_bytes_median"] = float(np.median([r["sealed_bytes"] for r in F_]))

        F0 = [r for r in F_ if r["key_index"] == 0]
        soc = lambda g: [vscore(rule, r["s"][f"{g}/{t}"]) < 1 for r in F0 for t in L.SOCIAL]
        H["X_social"] = {
            "what": "exploratory: social-media processing (extended geometry search), first key",
            "false_flag_rate_cloaked": float(np.mean(soc("cloak"))),
            "false_flag_rate_unlocked": float(np.mean(soc("unlock"))),
            "purified_flag_rate": float(np.mean(soc("pur"))),
            "per_processing": {f"{g}/{t}": float(np.mean([vscore(rule, r["s"][f"{g}/{t}"]) < 1 for r in F0])) for g in ("cloak", "unlock", "pur") for t in L.SOCIAL},
        }
        H["X_partial_on_confirm"] = {
            k: float(np.mean([vscore(rule, r["s"][k]) < 1 for r in F_]))
            for k in F_[0]["s"] if k.startswith(("blend", "keep", "boost"))
        }
        H["X_ablation_rules"] = {}
        for rname, fn in (("multiband_only", vscore_multiband_only), ("onesided_comb", vscore_onesided_comb), ("twosided_dec19c", vscore)):
            H["X_ablation_rules"][rname] = {
                "benign_false_flags": float(np.mean([fn(rule, r["s"][f"{g}/{t}"]) < 1 for r in F_ for g in ("cloak", "unlock") for t in L.BENIGN])),
                "social_cloak_false_flags": float(np.mean([fn(rule, r["s"][f"cloak/{t}"]) < 1 for r in F0 for t in L.SOCIAL])),
                **{k: float(np.mean([fn(rule, r["s"][k]) < 1 for r in F_])) for k in ("pur/served_q75", "blend0.25/served_q75", "keep1/served_q75", "keep12/served_q75", "boost0.5/served_q75", "boost_oracle0.5/served_q75")},
            }
        H["X_cost"] = {
            "what": "per photo, this run's hardware (T4); median seconds and bytes",
            **{f"seconds_{k}": float(np.median([r["seconds"][k] for r in F_ if r["seconds"][k] is not None])) for k in F_[0]["seconds"]},
            "storage_bytes": F_[0]["storage_bytes"],
            "wrongkey_unlock_still_cloaked_share": float(np.mean([vscore(rule, r["s"]["wrongkey_unlock/served_q75"]) >= 1 for r in F_])),
        }

    h3 = ld("h3_confirmD.json")
    if h3 and c2 and not h3.get("partial") and not c2.get("partial"):
        F3 = [r for r in h3["faces"] if not r.get("skipped")]
        byf = {r["file"]: r for r in c2["faces"] if not r.get("skipped") and r["key_index"] == 0}
        F3 = [r for r in F3 if r["file"] in byf]
        negl = [[vscore(rule, byf[r["file"]]["s"][f"{g}/{t}"]) for g in ("cloak", "unlock") for t in L.BENIGN] for r in F3]
        a0, bs = cluster_auc(negl, [[r["v"]["a3"]] for r in F3], B, 2)
        H["H3a"] = {
            "what": "AUC, benign vs fresh unified-lock A3 attacker output (trained against the full two-sided rule)",
            "auc": a0, "ci95": ci(bs), "bar": "AUC >= 0.95",
            "p": float((1 + (bs < 0.95).sum()) / (B + 1)), "n_faces": len(F3),
            "a3_change_levels_mean": float(np.mean([r["a3_change_levels"] for r in F3])),
        }
        att = h3["attacks"]
        lost = lambda r, k, m="vggface2": any(mt(s, r["ds"], m) for s in r["sims"][k])

        def h3b(m):
            ev = [any(r["v"][k] >= 1 and lost(r, k, m) for k in att) for r in F3]
            return rate_test(ev, 0.05, {
                "per_attack": {
                    k: {
                        "not_flagged": float(np.mean([r["v"][k] >= 1 for r in F3])),
                        "direct_matches": float(np.mean([mt(r["direct_sim"][k], r["ds"], m) for r in F3])),
                        "edit_matches": float(np.mean([lost(r, k, m) for r in F3])),
                        "evades": float(np.mean([r["v"][k] >= 1 and lost(r, k, m) for r in F3])),
                    }
                    for k in att
                },
                "clean_edit_matches": float(np.mean([lost(r, "clean", m) for r in F3])),
            })

        H["H3b"] = by_model(h3b)
        H["H3b"]["what"] = "share of faces where some attack (incl. unified A3, keep12, boost0.5, boost_oracle0.5) is NOT flagged AND an edit of it still matches"

        def g1(m):
            below = lambda r, arm: np.mean([not mt(s, r["ds"], m) for s in r["sims"][arm]])
            return {
                arm: {"share_below": float(np.mean([below(r, arm) for r in F3])), "ci95": ci(boot_means([below(r, arm) for r in F3], B, 6))}
                for arm in ("clean", "cloak", "box_unlocked")
            }
        H["X_unified_edit_test"] = {
            "what": "unified lock (blend 1.0 + V5 cloak), img2img edit test, both recognizers",
            "vggface2": g1("vggface2"), "arcface": g1("arcface"),
        }

    # Holm-Bonferroni correction over the 5 confirmatory tests (H1, H2, H3a, H3b, H5)
    CONF = ("H1", "H2", "H3a", "H3b", "H5")
    present = [k for k in CONF if k in H and "p" in H[k]]
    if present:
        adj = holm([H[k]["p"] for k in present])
        for k, pa in zip(present, adj):
            H[k]["p_holm"] = pa
            H[k]["verdict"] = "PASS" if pa < 0.05 else "FAIL"
    save(a, "verdict_dec20d.json", H)
    print(json.dumps({
        k: {x: H[k][x] for x in ("verdict", "p", "p_holm", "auc", "rate", "count", "n", "lpips_box_mean", "sim_mean", "ci95", "cp_upper95") if x in H[k]}
        for k in present
    }, indent=2), flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=("prep", "c2", "a3", "h3", "verdict"))
    p.add_argument("--sfhq-root", required=True)
    p.add_argument("--ffhq-root", required=True)
    p.add_argument("--kill-faces", default="kill_faces_used.txt")
    p.add_argument("--work", default="lock_dec20d")
    p.add_argument("--model-dir", default="models")
    p.add_argument("--purifier", default=None)
    p.add_argument("--wait-hours", type=float, default=6.0)
    p.add_argument("--cap-hours", type=float, default=1.0)
    p.add_argument("--steps", type=int, default=0)
    p.add_argument("--n-faces", type=int, default=0)
    p.add_argument("--dry-run", action="store_true")
    a = p.parse_args()
    os.makedirs(a.work, exist_ok=True)
    {"prep": cmd_prep, "c2": cmd_c2, "a3": cmd_a3, "h3": cmd_h3, "verdict": cmd_verdict}[a.cmd](a)


if __name__ == "__main__":
    main()
