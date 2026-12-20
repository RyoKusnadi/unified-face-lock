"""Dec 17b: two locks on top of the V5 keyed cloak (shared by the CPU design analysis and the Kaggle run).

C2  platform-enforced lock.  The platform keeps, per protected photo, the photo key and the one-byte-per-cell
    gain grid, so it can recompute the exact cloak pattern d.  An upload is "valid" if it still carries either
      - the cloak pattern d itself (a served or re-shared cloaked copy), or
      - the unlock tag t (a keyed, low-frequency, low-amplitude pattern the platform adds to the copy it
        legitimately unlocks for the person pictured).
    A purifier that strips the cloak also strips d, so the platform refuses or flags the purified upload.
    Score of a pattern p in an image y: a = max over small shifts and two geometry hypotheses of
      <bp(y), bp(p')> / <bp(p'), bp(p')>   inside the face box,
    where p' is p resampled to the upload's geometry and bp a band-pass (image minus a Gaussian blur).
    a is about 1 when the full pattern is present and about 0 when it is absent.

C1  identity lock.  The face (soft ellipse inside the 1.3x face box) is blended toward a keyed synthetic
    donor face (donor chosen by HMAC(key) from a pool of synthetic SFHQ faces, box-aligned, colour-matched);
    the platform keeps the residual (original minus locked) encrypted, so the key holder can restore it.
"""
import hashlib, hmac, io, math, zlib
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

SHIFT = 12            # crop hypothesis: search +-12 px around a centred crop
CROP_MAX = 48         # the crop hypothesis is tried only for uploads at most 48 px smaller than the master
SHIFT_SCALE = 2       # resize hypotheses (and same-size uploads): search +-2 px
HP_SIGMA = 2.0        # band-pass for the cloak pattern (image minus Gaussian blur, sigma 2 px)
TAG = dict(levels=1.0, f_lo=0.06, f_hi=0.16, bp_sigma=4.0)   # unlock tag: grey, RMS 1 grey level, 0.06-0.16 cyc/px


# ---------------------------------------------------------------- small image helpers
def from8(a, dev):
    return torch.tensor(np.ascontiguousarray(a), dtype=torch.float32, device=dev).permute(2, 0, 1) / 127.5 - 1


def to8(x):
    return ((x.clamp(-1, 1) + 1) * 127.5).round().byte().permute(1, 2, 0).cpu().numpy()


def jpeg(a8, q):
    b = io.BytesIO(); Image.fromarray(np.ascontiguousarray(a8)).save(b, "JPEG", quality=q)
    return np.asarray(Image.open(io.BytesIO(b.getvalue())).convert("RGB")), len(b.getvalue())


def resize8(a8, s, method=Image.BICUBIC):
    h, w = a8.shape[:2]
    return np.asarray(Image.fromarray(a8).resize((max(1, round(w * s)), max(1, round(h * s))), method))


# Benign processing of the served copy (served = JPEG 75 of the platform's master).
BENIGN = ("served_q75", "q50", "q95", "half", "crop8", "screen")


def benign(served8, name):
    """The benign transform 'name' applied to a served JPEG-75 copy. Returns (image, geometry hint)."""
    if name == "served_q75":
        return served8
    if name == "q50":
        return jpeg(served8, 50)[0]
    if name == "q95":
        return jpeg(served8, 95)[0]
    if name == "half":                     # downscale 0.5x (bicubic) and re-encode
        return jpeg(resize8(served8, 0.5), 85)[0]
    if name == "crop8":                    # crop 8 px off every side and re-encode
        return jpeg(served8[8:-8, 8:-8], 85)[0]
    if name == "screen":                   # screenshot-like: 0.83x bilinear resample, re-encode q90
        return jpeg(resize8(served8, 0.83, Image.BILINEAR), 90)[0]
    raise ValueError(name)


def gblur(x, s):
    """x (C,H,W) or (B,C,H,W); separable Gaussian, reflect padding."""
    sq = x.dim() == 3
    if sq:
        x = x[None]
    r = int(3 * s + 0.5); t = torch.arange(-r, r + 1, device=x.device, dtype=x.dtype)
    k = torch.exp(-t ** 2 / (2 * s * s)); k = k / k.sum(); C = x.shape[1]
    x = F.pad(x, (r, r, r, r), mode="reflect")
    x = F.conv2d(x, k.view(1, 1, 1, -1).repeat(C, 1, 1, 1), groups=C)
    x = F.conv2d(x, k.view(1, 1, -1, 1).repeat(C, 1, 1, 1), groups=C)
    return x[0] if sq else x


def bp(x, s):
    return x - gblur(x, s)


# ---------------------------------------------------------------- unlock tag
def tag_field(pkey, S, dev):
    """Keyed band-limited Gaussian grey pattern (same in R, G, B; shape (3,S,S)), RMS TAG['levels'] grey levels, in [-1,1] units."""
    seed = int.from_bytes(hashlib.sha256(pkey + b"|unlock-tag").digest()[:8], "big")
    g = torch.Generator().manual_seed(seed)
    n = torch.randn(1, S, S, generator=g)            # luminance only: JPEG keeps luma, subsamples chroma
    fy = torch.fft.fftfreq(S)[:, None]; fx = torch.fft.rfftfreq(S)[None, :]
    r = torch.sqrt(fy ** 2 + fx ** 2); m = ((r >= TAG["f_lo"]) & (r <= TAG["f_hi"])).float()
    t = torch.fft.irfft2(torch.fft.rfft2(n) * m, s=(S, S))
    t = t / t.pow(2).mean(dim=(1, 2), keepdim=True).sqrt()
    return (t * TAG["levels"] / 127.5).repeat(3, 1, 1).to(dev)


def box_mask(b, S, dev, feather=8.0):
    m = torch.zeros(1, S, S, device=dev); m[:, b[1]:b[3], b[0]:b[2]] = 1
    return gblur(m, feather / 2).clamp(0, 1) * m       # soft inside edge, zero outside the box


# ---------------------------------------------------------------- matched-filter score
def _hyps(h, w, S):
    """Geometry hypotheses for an upload of size (h,w) derived from an S x S master: (scale, offset y, offset x)."""
    H = []
    if (h, w) == (S, S):
        return [(1.0, 0, 0)]
    H.append((w / S, 0, 0))                                    # resized copy
    if h < S and w < S and S - min(h, w) <= CROP_MAX:
        H.append((1.0, (S - h) // 2, (S - w) // 2))             # small centred crop at scale 1
    return H


def score(y8, pats, b, dev, sigmas):
    """y8: upload (uint8 HWC); pats: list of (3,S,S) patterns at master geometry; b: face box at master geometry;
    sigmas: band-pass sigma per pattern. Returns a list of scores (one per pattern)."""
    S = pats[0].shape[-1]
    y = from8(y8, dev); h, w = y.shape[-2:]
    out = [-1e9] * len(pats)
    for (s, oy, ox) in _hyps(h, w, S):
        shift = SHIFT if (oy or ox) else SHIFT_SCALE
        for i, (p, sg) in enumerate(zip(pats, sigmas)):
            if s != 1.0:
                ps = F.interpolate(p[None], size=(h, w), mode="bilinear", antialias=True, align_corners=False)[0]
                bb = [int(round(v * s)) for v in b]
            else:
                ps = p[:, oy:oy + h, ox:ox + w] if (oy or ox) else p
                bb = [b[0] - ox, b[1] - oy, b[2] - ox, b[3] - oy]
            bb = [max(shift, bb[0]), max(shift, bb[1]), min(w - shift, bb[2]), min(h - shift, bb[3])]
            if bb[2] - bb[0] < 16 or bb[3] - bb[1] < 16:
                continue
            T = bp(ps, sg)[:, bb[1]:bb[3], bb[0]:bb[2]]
            Y = bp(y, sg)[:, bb[1] - shift:bb[3] + shift, bb[0] - shift:bb[2] + shift]
            c = F.conv2d(Y[None], T[None])[0, 0] / T.pow(2).sum().clamp_min(1e-12)
            out[i] = max(out[i], float(c.max()))
    return out


# ---------------------------------------------------------------- identity lock
def donor_index(pkey, n):
    return int.from_bytes(hmac.new(pkey, b"identity-lock-donor", hashlib.sha256).digest()[:8], "big") % n


def ellipse_mask(b, S, feather_frac=0.08):
    x0, y0, x1, y1 = b; cx, cy = (x0 + x1) / 2, (y0 + y1) / 2; ax, ay = (x1 - x0) * 0.42, (y1 - y0) * 0.46
    yy, xx = np.mgrid[0:S, 0:S].astype(np.float32)
    r = np.sqrt(((xx - cx) / ax) ** 2 + ((yy - cy) / ay) ** 2)
    f = feather_frac * 2
    return np.clip((1 + f / 2 - r) / f, 0, 1).astype(np.float32)


def aligned_donor(d8, dbox, b, S):
    """Donor face region (its grown box dbox) resized onto the target's grown box b, as an S x S canvas."""
    can = np.zeros((S, S, 3), np.float32)
    crop = Image.fromarray(d8).crop(tuple(dbox)).resize((b[2] - b[0], b[3] - b[1]), Image.LANCZOS)
    can[b[1]:b[3], b[0]:b[2]] = np.asarray(crop, np.float32)
    return can


def donor_canvas(x8, b, d8, dbox):
    """The donor face aligned to x8's box and colour-matched to x8 inside the ellipse (float32 S x S x 3)."""
    S = x8.shape[0]
    w = ellipse_mask(b, S) > 0.5
    don = aligned_donor(d8, dbox, b, S); x = x8.astype(np.float32)
    for c in range(3):
        mu_x, sd_x = x[..., c][w].mean(), x[..., c][w].std() + 1e-6
        mu_d, sd_d = don[..., c][w].mean(), don[..., c][w].std() + 1e-6
        don[..., c] = (don[..., c] - mu_d) / sd_d * sd_x + mu_x
    return don


def lock(x8, b, d8, dbox, beta):
    """Identity lock of x8 (S x S) with donor d8 (S x S, grown box dbox). Returns uint8 locked image."""
    m = ellipse_mask(b, x8.shape[0])[..., None]
    out = x8.astype(np.float32) * (1 - beta * m) + donor_canvas(x8, b, d8, dbox) * beta * m
    return np.clip(np.round(out), 0, 255).astype(np.uint8)


def residual_encode(x8, locked8, b):
    """Exact residual (original minus locked) inside the box, stored losslessly (int16, zlib level 9).
    The platform keeps it encrypted next to the key. Returns (bytes, residual int16)."""
    r = x8[b[1]:b[3], b[0]:b[2]].astype(np.int16) - locked8[b[1]:b[3], b[0]:b[2]]
    blob = zlib.compress(r.tobytes(), 9)
    dec = np.frombuffer(zlib.decompress(blob), np.int16).reshape(r.shape)
    assert np.array_equal(dec, r)
    return len(blob), dec.copy()


def residual_apply(locked8, rdec, b):
    out = locked8.astype(np.int16).copy()
    out[b[1]:b[3], b[0]:b[2]] += rdec
    return np.clip(out, 0, 255).astype(np.uint8)


# ---------------------------------------------------------------- multi-band check (Dec 17b revision)
SOCIAL = ("wa", "ig", "flip", "rot3", "rotm3", "crop5")      # exploratory social-media processing
BANDS = ((0.06, 0.14), (0.15, 0.25), (0.25, 0.38))           # around the cloak's 0.1 / 0.2 / 0.3 cyc/px waves (master scale)
ANGLES_EXT = (-3.0, -2.25, -1.5, -0.75, 0.0, 0.75, 1.5, 2.25, 3.0)
CROP_MAX_EXT = 64


def social(served8, name):
    """Exploratory social-media processing of a served copy."""
    if name == "wa":          # messaging app: downscale (1600 -> 1080 px ratio) and strong recompression
        return jpeg(resize8(served8, 0.675), 70)[0]
    if name == "ig":          # photo app: same ratio, Lanczos, q72
        return jpeg(resize8(served8, 0.675, Image.LANCZOS), 72)[0]
    if name == "flip":
        return jpeg(np.ascontiguousarray(served8[:, ::-1]), 85)[0]
    if name in ("rot3", "rotm3"):
        ang = 3.0 if name == "rot3" else -3.0
        return jpeg(np.asarray(Image.fromarray(served8).rotate(ang, resample=Image.BICUBIC)), 85)[0]
    if name == "crop5":       # mild centred crop, 5% per side
        S = served8.shape[0]; c = int(round(0.05 * S))
        return jpeg(served8[c:S - c, c:S - c], 80)[0]
    raise ValueError(name)


_benign_std = benign
def benign(served8, name):
    return social(served8, name) if name in SOCIAL else _benign_std(served8, name)


def _rotate(p, ang):
    if ang == 0:
        return p
    t = math.radians(ang); c, s = math.cos(t), math.sin(t)
    th = torch.tensor([[c, -s, 0.0], [s, c, 0.0]], dtype=p.dtype, device=p.device)[None]
    g = F.affine_grid(th, (1,) + tuple(p.shape), align_corners=False)
    return F.grid_sample(p[None], g, mode="bicubic", padding_mode="zeros", align_corners=False)[0]


def band_mask(h, w, lo, hi, dev):
    fy = torch.fft.fftfreq(h, device=dev)[:, None]; fx = torch.fft.rfftfreq(w, device=dev)[None, :]
    r = torch.sqrt(fy ** 2 + fx ** 2)
    return ((r >= lo) & (r < hi)).float()


def bandf(x, m):
    return torch.fft.irfft2(torch.fft.rfft2(x) * m, s=x.shape[-2:])


def band_scores(y8, d, b, dev, ext=False, bands=BANDS, hp=HP_SIGMA):
    """Pattern amplitude of d in the upload, broadband (as score()) and per band (BANDS) at the best alignment.
    ext=True also tries horizontal flips, rotations up to +-3 degrees and crops up to 64 px (social-media set)."""
    S = d.shape[-1]; y = from8(y8, dev); h, w = y.shape[-2:]
    hyps = []
    for (s, oy, ox) in _hyps(h, w, S):
        hyps.append((s, oy, ox))
    if ext and h < S and w < S and CROP_MAX < S - min(h, w) <= CROP_MAX_EXT:
        hyps.append((1.0, (S - h) // 2, (S - w) // 2))
    angs = ANGLES_EXT if ext else (0.0,)
    flips = (False, True) if ext else (False,)
    yb = bp(y, hp); best = None
    for (s, oy, ox) in hyps:
        shift = SHIFT if (oy or ox) else SHIFT_SCALE
        if s != 1.0:
            p0 = F.interpolate(d[None], size=(h, w), mode="bicubic", antialias=True, align_corners=False)[0]
            bb0 = [int(round(v * s)) for v in b]
        else:
            p0 = d[:, oy:oy + h, ox:ox + w] if (oy or ox) else d
            bb0 = [b[0] - ox, b[1] - oy, b[2] - ox, b[3] - oy]
        for fl in flips:
            pf = p0.flip(-1) if fl else p0
            bbf = [w - bb0[2], bb0[1], w - bb0[0], bb0[3]] if fl else bb0
            for ang in angs:
                ps = _rotate(pf, ang); m = 8 if ang else 0
                bb = [max(shift, bbf[0] + m), max(shift, bbf[1] + m), min(w - shift, bbf[2] - m), min(h - shift, bbf[3] - m)]
                if bb[2] - bb[0] < 16 or bb[3] - bb[1] < 16:
                    continue
                T = bp(ps, hp)[:, bb[1]:bb[3], bb[0]:bb[2]]
                Y = yb[:, bb[1] - shift:bb[3] + shift, bb[0] - shift:bb[2] + shift]
                c = F.conv2d(Y[None], T[None])[0, 0] / T.pow(2).sum().clamp_min(1e-12)
                v = float(c.max())
                if best is None or v > best[0]:
                    k = int(c.argmax()); dy, dx = divmod(k, c.shape[1])
                    best = (v, ps, bb, dy - shift, dx - shift, s, fl, ang)
    v, ps, bb, dy, dx, s, fl, ang = best
    out = []
    for lo, hi in bands:
        lo_i, hi_i = lo / s, min(hi / s, 0.5)
        if lo_i >= 0.49:
            out.append(float("nan")); continue
        mk = band_mask(h, w, lo_i, hi_i, dev)
        T = bandf(ps, mk)[:, bb[1]:bb[3], bb[0]:bb[2]]
        Y = bandf(y, mk)[:, bb[1] + dy:bb[3] + dy, bb[0] + dx:bb[2] + dx]
        out.append(float((Y * T).sum() / T.pow(2).sum().clamp_min(1e-12)))
    return {"broad": v, "bands": out, "hyp": {"scale": s, "flip": fl, "angle": ang, "dy": dy, "dx": dx}}


TAG_BAND = ((TAG["f_lo"], TAG["f_hi"]),)


def check(y8, d, t, b, dev, ext=False):
    """(cloak amplitude in band 1, in band 2, tag amplitude, broadband cloak amplitude [ablation only])."""
    bs = band_scores(y8, d, b, dev, ext, bands=BANDS[:2]); a = bs["bands"]
    g = band_scores(y8, t, b, dev, ext, bands=TAG_BAND, hp=TAG["bp_sigma"])["bands"][0]
    return a[0], a[1], g, bs["broad"]


# ---------------------------------------------------------------- sealed residual (stand-in for AES-GCM)
def _ks(key, nonce, n):
    return np.frombuffer(hashlib.shake_256(b"dec17b-residual|" + key + nonce).digest(n), np.uint8)


def seal(key, blob, nonce):
    """Encrypt-then-MAC: SHAKE-256 keystream XOR, HMAC-SHA256 tag. Returns nonce + ct + tag."""
    ct = (np.frombuffer(blob, np.uint8) ^ _ks(key, nonce, len(blob))).tobytes()
    mk = hmac.new(key, b"dec17b-mac", hashlib.sha256).digest()
    return nonce + ct + hmac.new(mk, nonce + ct, hashlib.sha256).digest()


def unseal(key, sealed, authenticate=True):
    """Plaintext bytes, or None if the tag does not verify (authenticate=True)."""
    nonce, ct, tag = sealed[:12], sealed[12:-32], sealed[-32:]
    mk = hmac.new(key, b"dec17b-mac", hashlib.sha256).digest()
    if authenticate and not hmac.compare_digest(tag, hmac.new(mk, nonce + ct, hashlib.sha256).digest()):
        return None
    return (np.frombuffer(ct, np.uint8) ^ _ks(key, nonce, len(ct))).tobytes()
