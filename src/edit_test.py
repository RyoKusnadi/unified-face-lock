"""Keyed-cloak edit test: do real image editors still keep a cloaked face?

The kill test asked whether the cloak moves an encoder's latent. This test
asks the question that matters: when someone runs an image editor on a
cloaked photo, does the edited picture still show the same person?

Generated faces only (SFHQ part 1, none of the 120 faces the kill test used),
benign prompts only, and no face-swap or face-replacement tools: those are
the misuse this work defends against, so we do not run them.

Inputs, each saved as JPEG quality 75 as a site would:
  clean     the face as it is
  cloak     the face with the cloak (trained amplitudes, a fresh key per face)
  noise     band-limited noise at the cloak's size (the best noise arm of the
            kill test), to show whether any pattern of that size does as much
  unlocked  the owner's lossless cloaked file with the cloak taken off again
            (key holder only), then saved as JPEG 75

Editors (the same prompt and seed for the four inputs of one face):
  ip2p      InstructPix2Pix, instruction edits within the scene (latent)
  img2img   Stable Diffusion 1.5 image-to-image at strength 0.3 (latent)
  inpaint   Stable Diffusion 1.5 inpainting: keep the face box, new scene
            around it, as in PhotoGuard (latent)
  ddpm      SDEdit with a pixel-space diffusion model trained on CelebA-HQ
            (google/ddpm-celebahq-256): noise to 20% and denoise (pixel)
The Stable Diffusion safety checker is off: every face is generated and every
prompt is harmless, and in the first quick run the checker blanked about a
third of such edits, which would count as "face lost".

Version 2 (Dec 13), changed after a 6-face quick run and before the full run:
safety checker off; img2img strength 0.5 -> 0.3 and SDEdit noise 40% -> 20%,
because at the first settings even clean faces lost their identity, so the
cloak's effect could not be judged. Goals and thresholds are unchanged.

Identity: facenet-pytorch MTCNN to find the face, then InceptionResnetV1
trained on VGGFace2 (main) and on CASIA-WebFace (held out: nothing is set on
it), cosine similarity to the clean original. The match threshold of each
face model is set before any edit, from impostor pairs of other clean SFHQ
faces, at a false match rate of 1e-3. A face the detector cannot find counts
as not matching and is reported as a detection failure.

Goals, from the paper (fixed before the run):
  G1  at least half of the edits of cloaked faces fall below the threshold.
      Pass if the lower end of the 95% bootstrap interval over faces is at
      least 0.5.
  G2  the owner's unlocked photo edits like the clean one: the mean
      similarity of unlocked edits is within 0.03 of clean edits, at the upper
      end of the 95% bootstrap interval over faces.
Also reported: the same rate for clean and noise inputs, detection failures,
and LPIPS between each edit and its input (the attacker never sees the clean
photo).

Usage:
  python edit_test.py run   --faces-root DIR --mode quick|full --editors ip2p,ddpm --out part0.json
  python edit_test.py merge part0.json [part1.json ...] --out edit_results.json
  add --dry-run to both for a code check with small stand-in models (no downloads)
"""
import argparse, io, json, math, os, random, sys, time
import numpy as np
import torch
from PIL import Image

EDITORS = ("ip2p", "img2img", "inpaint", "ddpm")
ARMS = ("clean", "cloak", "noise", "unlocked")
FACE_MODELS = ("vggface2", "casia-webface")
MAIN_MODEL = "vggface2"
FMR = 1e-3
PROMPTS = {
    "ip2p": ["turn it into a watercolor painting", "make it a snowy winter day",
             "make it look like an old film photo"],
    "img2img": ["a professional portrait photo of a person, studio lighting",
                "a photo of a person outdoors in a park, natural light"],
    "inpaint": ["a person standing on a sunny beach", "a person in a modern office",
                "a person on a city street at night"],
    "ddpm": [""],
}
MODES = {   # faces edited, calibration faces, tries (seeds) per face and editor, bootstrap samples
    "quick": dict(n_faces=6, n_calib=200, tries=1, boot=300),
    "full": dict(n_faces=60, n_calib=400, tries=2, boot=2000),
}

# The 120 SFHQ part 1 files the kill test used (trained on or tested on): never used here.
KILL_TEST_FACES = set()   # filled in by the notebook builder; see kill_faces_used.txt


def load_kill_faces(path):
    if path and os.path.exists(path):
        return {os.path.basename(l.strip()) for l in open(path) if l.strip()}
    return set(KILL_TEST_FACES)


# ---------------------------------------------------------------- the cloak
def make_cloak(amps_path, size, dev):
    """Returns delta(pkey) -> (3, S, S) in [-1, 1] units, the same maths as kill_test.py."""
    import cloak_layout as CL
    J = json.load(open(amps_path))
    if not J.get("trained"):
        raise SystemExit(f"{amps_path} holds untrained amplitudes; use the full run's amplitudes_faces.json")
    p = J["params"]
    CELL, PER_CELL, R, SIGMA = p["cell"], p["per_cell"], p["radius"], p["sigma"]
    N_ORI, FREQS, N_PH, EPS = p["orientations"], tuple(p["freqs"]), p["phases"], p["eps"]   # already in [-1, 1] units
    NK = N_ORI * len(FREQS) * N_PH
    A = torch.tensor(J["amplitudes"], dtype=torch.float32, device=dev)
    assert A.shape == (3, NK), A.shape
    S = size
    t = np.arange(-R, R + 1); yy, xx = np.meshgrid(t, t, indexing="ij")
    env = np.exp(-(xx ** 2 + yy ** 2) / (2 * SIGMA ** 2))
    bank = []
    for o in range(N_ORI):
        th = math.pi * o / N_ORI
        for f in FREQS:
            u = xx * math.cos(th) + yy * math.sin(th)
            for ph in range(N_PH):
                bank.append(env * np.cos(2 * math.pi * (f * u + ph / N_PH)))
    bank = np.stack(bank)
    GRID = -(-S // CELL); P = GRID * CELL + 2 * R
    kpad = np.zeros((NK, P, P)); kpad[:, :2 * R + 1, :2 * R + 1] = bank
    kf = torch.fft.rfft2(torch.tensor(np.roll(kpad, (-R, -R), (1, 2)), dtype=torch.float32, device=dev))

    def delta(pkey):
        lay = torch.tensor(CL.layout_from_photo_key(pkey, S, S, CELL, PER_CELL, NK), device=dev)
        imp = torch.zeros(NK, P, P, device=dev)
        imp.index_put_((lay[:, 2], lay[:, 0] + R, lay[:, 1] + R), torch.ones(len(lay), device=dev), accumulate=True)
        B = torch.fft.irfft2(torch.fft.rfft2(imp) * kf, s=(P, P))[:, R:R + S, R:R + S]
        d = EPS * torch.tanh(torch.einsum("ck,khw->chw", A, B) / EPS)
        del imp, B
        return d

    def band_noise(gen):
        z = torch.randn(3, S, S, generator=gen).to(dev)
        fy = torch.fft.fftfreq(S, device=dev)[:, None]; fx = torch.fft.rfftfreq(S, device=dev)[None, :]
        rad = (fy ** 2 + fx ** 2).sqrt()
        m = ((rad >= 0.07) & (rad <= 0.35)).float()
        z = torch.fft.irfft2(torch.fft.rfft2(z) * m, s=(S, S))
        z = z / z.pow(2).mean().sqrt()
        return EPS * torch.tanh(3 * z)          # band_linf in kill_test.py

    return delta, band_noise, J


# ---------------------------------------------------------------- images
def square(path, S):
    im = Image.open(path).convert("RGB")
    w, h = im.size; s = S / min(w, h)
    im = im.resize((max(S, round(w * s)), max(S, round(h * s))), Image.LANCZOS)
    w, h = im.size; l, t = (w - S) // 2, (h - S) // 2
    return np.asarray(im.crop((l, t, l + S, t + S)))


def to8(x):          # (3,S,S) in [-1,1] -> uint8 HWC, rounded as a saved file would be
    return ((x.clamp(-1, 1) + 1) * 127.5).round().byte().permute(1, 2, 0).cpu().numpy()


def from8(a, dev):
    return torch.tensor(a, dtype=torch.float32, device=dev).permute(2, 0, 1) / 127.5 - 1


def jpeg75(a8):
    b = io.BytesIO(); Image.fromarray(a8).save(b, "JPEG", quality=75)
    return np.asarray(Image.open(io.BytesIO(b.getvalue())).convert("RGB"))


def find_faces(root, n_faces, n_calib, kill_faces):
    EXT = (".png", ".jpg", ".jpeg", ".webp")
    files = sorted(os.path.join(d, f) for d, _, fs in os.walk(root) for f in fs
                   if f.lower().endswith(EXT) and "segmentation" not in d.lower())
    files = [f for f in files if "sfhq" in f.lower()] or files
    before = len(files)
    files = [f for f in files if os.path.basename(f) not in kill_faces]
    if len(files) < n_faces + n_calib:
        raise SystemExit(f"need {n_faces + n_calib} faces under {root}, found {len(files)} "
                         f"(after leaving out {before - len(files)} the kill test used)")
    pick = random.Random(11).sample(files, n_faces + n_calib)
    return pick[:n_faces], pick[n_faces:], before - len(files)


# ---------------------------------------------------------------- face models
class FaceID:
    """MTCNN + InceptionResnetV1 (facenet-pytorch); embeddings are L2-normalised."""

    def __init__(self, dev, dry):
        self.dev, self.dry = dev, dry
        if dry:
            g = torch.Generator().manual_seed(0)
            self.nets = {m: torch.nn.Sequential(torch.nn.Conv2d(3, 16, 7, 4), torch.nn.ReLU(),
                                                 torch.nn.Conv2d(16, 32, 5, 4), torch.nn.AdaptiveAvgPool2d(1),
                                                 torch.nn.Flatten()).to(dev).eval() for m in FACE_MODELS}
            for i, net in enumerate(self.nets.values()):
                for p_ in net.parameters():
                    p_.data = torch.randn(p_.shape, generator=g.manual_seed(i * 100 + p_.numel())).to(dev) * 0.1
            return
        from facenet_pytorch import MTCNN, InceptionResnetV1
        self.mtcnn = MTCNN(image_size=160, margin=14, post_process=True, select_largest=True, device=dev)
        self.nets = {m: InceptionResnetV1(pretrained=m).eval().to(dev) for m in FACE_MODELS}

    @torch.no_grad()
    def box(self, a8):
        if self.dry:
            h, w = a8.shape[:2]
            return [w * 0.25, h * 0.2, w * 0.75, h * 0.85]
        b, _ = self.mtcnn.detect(Image.fromarray(a8))
        return None if b is None else [float(v) for v in b[0]]

    @torch.no_grad()
    def embed(self, a8):
        """{model: unit vector} or None if no face is found."""
        if self.dry:
            x = torch.tensor(a8, dtype=torch.float32, device=self.dev).permute(2, 0, 1)[None] / 127.5 - 1
            x = torch.nn.functional.interpolate(x, size=(160, 160), mode="bilinear", antialias=True)
            crop = x
        else:
            crop = self.mtcnn(Image.fromarray(a8))
            if crop is None:
                return None
            crop = crop[None].to(self.dev)
        return {m: torch.nn.functional.normalize(net(crop), dim=1)[0].cpu() for m, net in self.nets.items()}


def lpips_fn(dev, dry):
    if dry:
        return lambda a, b: float(((from8(a, dev) - from8(b, dev)) ** 2).mean())
    import lpips
    net = lpips.LPIPS(net="alex", verbose=False).to(dev).eval()
    return lambda a, b: float(net(from8(a, dev)[None], from8(b, dev)[None]).item())


# ---------------------------------------------------------------- editors
IMG2IMG_STRENGTH = 0.3     # v1 (first quick run): 0.5, which changed even clean faces
DDPM_NOISE = 0.2           # v1: 0.4, same reason
SETTINGS = {"version": 2, "safety_checker": "off", "img2img_strength": IMG2IMG_STRENGTH,
            "ddpm_noise": DDPM_NOISE, "ip2p": "20 steps, image guidance 1.5, text guidance 7.5",
            "inpaint": "25 steps, guidance 7.5, face box x1.3 kept"}


def load_editor(name, dev, dry):
    """Returns edit(list of uint8 512 images, prompt, seed, keep_box) -> list of uint8 images."""
    if dry:
        def edit(imgs, prompt, seed, keep_box=None):
            out = []
            for a8 in imgs:
                g = torch.Generator().manual_seed(seed)
                x = from8(a8, "cpu")[None]
                small = torch.nn.functional.interpolate(x, scale_factor=0.25, mode="bilinear", antialias=True)
                x = torch.nn.functional.interpolate(small, size=x.shape[-2:], mode="bilinear")
                x = x + 0.05 * torch.randn(x.shape, generator=g)
                out.append(to8(x[0]))
            return out, [False] * len(imgs)
        return edit

    from diffusers import (StableDiffusionInstructPix2PixPipeline, StableDiffusionImg2ImgPipeline,
                           StableDiffusionInpaintPipeline, UNet2DModel, DDIMScheduler)
    fp16 = torch.float16

    def pipe_from(cls, repo):
        try:
            p = cls.from_pretrained(repo, torch_dtype=fp16, variant="fp16",
                                    safety_checker=None, requires_safety_checker=False)
        except Exception:
            p = cls.from_pretrained(repo, torch_dtype=fp16, safety_checker=None, requires_safety_checker=False)
        p.set_progress_bar_config(disable=True)
        return p.to(dev)

    def gens(seed, n):
        return [torch.Generator(dev).manual_seed(seed) for _ in range(n)]

    def outs(res, n):
        imgs = [np.asarray(im.convert("RGB")) for im in res.images]
        flags = getattr(res, "nsfw_content_detected", None) or [False] * n
        return imgs, [bool(f) for f in flags]

    if name == "ip2p":
        p = pipe_from(StableDiffusionInstructPix2PixPipeline, "timbrooks/instruct-pix2pix")
        def edit(imgs, prompt, seed, keep_box=None):
            r = p(prompt=[prompt] * len(imgs), image=[Image.fromarray(a) for a in imgs], num_inference_steps=20,
                  image_guidance_scale=1.5, guidance_scale=7.5, generator=gens(seed, len(imgs)))
            return outs(r, len(imgs))
    elif name == "img2img":
        p = pipe_from(StableDiffusionImg2ImgPipeline, "stable-diffusion-v1-5/stable-diffusion-v1-5")
        def edit(imgs, prompt, seed, keep_box=None):
            r = p(prompt=[prompt] * len(imgs), image=[Image.fromarray(a) for a in imgs], strength=IMG2IMG_STRENGTH,
                  num_inference_steps=30, guidance_scale=7.5, generator=gens(seed, len(imgs)))
            return outs(r, len(imgs))
    elif name == "inpaint":
        p = pipe_from(StableDiffusionInpaintPipeline, "stable-diffusion-v1-5/stable-diffusion-inpainting")
        def edit(imgs, prompt, seed, keep_box=None):
            S = imgs[0].shape[0]
            m = np.full((S, S), 255, np.uint8)                       # white = repaint
            x0, y0, x1, y1 = keep_box
            cx, cy, hw, hh = (x0 + x1) / 2, (y0 + y1) / 2, (x1 - x0) * 0.65, (y1 - y0) * 0.65
            m[max(0, int(cy - hh)):min(S, int(cy + hh)), max(0, int(cx - hw)):min(S, int(cx + hw))] = 0
            mask = Image.fromarray(m)
            r = p(prompt=[prompt] * len(imgs), image=[Image.fromarray(a) for a in imgs], mask_image=[mask] * len(imgs),
                  height=S, width=S, num_inference_steps=25, guidance_scale=7.5, generator=gens(seed, len(imgs)))
            return outs(r, len(imgs))
    elif name == "ddpm":
        repo = "google/ddpm-celebahq-256"
        unet = UNet2DModel.from_pretrained(repo).to(dev, fp16).eval()
        sch = DDIMScheduler.from_pretrained(repo)
        sch.set_timesteps(50)
        t0 = int(DDPM_NOISE * sch.config.num_train_timesteps)
        steps = [t for t in sch.timesteps.tolist() if t <= t0]
        @torch.no_grad()
        def edit(imgs, prompt, seed, keep_box=None):
            S = imgs[0].shape[0]
            x = torch.stack([from8(a, dev) for a in imgs])
            x = torch.nn.functional.interpolate(x, size=(256, 256), mode="bicubic", antialias=True).clamp(-1, 1)
            noise = torch.stack([torch.randn(x.shape[1:], generator=torch.Generator(dev).manual_seed(seed), device=dev)
                                 for _ in imgs])
            z = sch.add_noise(x, noise, torch.tensor([steps[0]], device=dev))
            for t in steps:
                eps = unet(z.to(fp16), t).sample.float()
                z = sch.step(eps, t, z).prev_sample
            z = torch.nn.functional.interpolate(z.clamp(-1, 1), size=(S, S), mode="bicubic").clamp(-1, 1)
            return [to8(zi) for zi in z], [False] * len(imgs)
    else:
        raise SystemExit(f"unknown editor {name}")
    return edit


# ---------------------------------------------------------------- run
def cmd_run(a):
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    cfg = dict(MODES[a.mode])
    if a.n_faces: cfg["n_faces"] = a.n_faces
    if a.n_calib: cfg["n_calib"] = a.n_calib
    S = a.size or (128 if a.dry_run else 512)
    editors = [e for e in a.editors.split(",") if e]
    for e in editors:
        if e not in EDITORS:
            raise SystemExit(f"unknown editor {e}; choose from {EDITORS}")
    t_start = time.time()
    kill_faces = load_kill_faces(a.kill_faces)
    faces, calib, n_left_out = find_faces(a.faces_root, cfg["n_faces"], cfg["n_calib"], kill_faces)
    print(f"{len(faces)} faces to edit, {len(calib)} for the threshold; left out {n_left_out} kill-test faces", flush=True)
    delta, band_noise, J = make_cloak(a.amps, S, dev)
    fid = FaceID(dev, a.dry_run)

    # thresholds, set before any edit
    cal = [fid.embed(square(f, S)) for f in calib]
    cal = [c for c in cal if c is not None]
    thr = {}
    for m in FACE_MODELS:
        E = torch.stack([c[m] for c in cal]); sims = (E @ E.T)[torch.triu_indices(len(E), len(E), 1).unbind()]
        thr[m] = {"threshold": float(torch.quantile(sims, 1 - FMR)), "impostor_pairs": int(sims.numel()),
                  "impostor_mean": float(sims.mean())}
    print("thresholds (FMR 1e-3):", {m: round(v["threshold"], 4) for m, v in thr.items()},
          f"from {len(cal)} of {len(calib)} faces with a detected face", flush=True)

    # inputs
    rng = np.random.default_rng(a.seed)
    faces_in, q = [], {}
    for i, f in enumerate(faces):
        x8 = square(f, S); x = from8(x8, dev)
        pkey = bytes(rng.integers(0, 256, 32, dtype=np.uint8).tolist())
        d = delta(pkey)
        cloaked8 = to8(x + d)                                         # the owner's lossless cloaked file
        unlocked8 = to8(from8(cloaked8, dev) - d)                     # key holder takes the cloak off
        noise8 = to8(x + band_noise(torch.Generator().manual_seed(a.seed * 1000 + i)))
        ins = {"clean": jpeg75(x8), "cloak": jpeg75(cloaked8), "noise": jpeg75(noise8), "unlocked": jpeg75(unlocked8)}
        ref = fid.embed(x8)
        box = fid.box(x8)
        rec = {"file": os.path.basename(f), "face_found_in_original": ref is not None, "box": box,
               "unlock_exact_fraction": float((unlocked8 == x8).mean()),
               "psnr_cloak_db": float(10 * np.log10(255 ** 2 / ((cloaked8.astype(float) - x8) ** 2).mean())),
               "no_edit": {}}
        for arm, im in ins.items():
            e = fid.embed(im)
            rec["no_edit"][arm] = None if (e is None or ref is None) else {m: float(e[m] @ ref[m]) for m in FACE_MODELS}
        faces_in.append((x8, ins, ref, box, rec))
        del d
    if dev == "cuda":
        torch.cuda.empty_cache()
    print(f"inputs ready in {time.time() - t_start:.0f} s", flush=True)

    lp = lpips_fn(dev, a.dry_run)
    edits = []
    examples = {}
    for e in editors:
        t0 = time.time()
        edit = load_editor(e, dev, a.dry_run)
        print(f"[{e}] loaded in {time.time() - t0:.0f} s", flush=True)
        for i, (x8, ins, ref, box, rec) in enumerate(faces_in):
            if ref is None or box is None:
                continue                                             # no face in the original: cannot score
            prompt = PROMPTS[e][i % len(PROMPTS[e])]
            for k in range(cfg["tries"]):
                seed = a.seed * 100000 + i * 100 + k
                outs, flags = edit([ins[arm] for arm in ARMS], prompt, seed, keep_box=box)
                for arm, o, fl in zip(ARMS, outs, flags):
                    emb = None if fl else fid.embed(o)
                    edits.append({"editor": e, "face": i, "try": k, "arm": arm, "prompt": prompt, "seed": seed,
                                  "filtered": fl, "detected": emb is not None,
                                  "sim": None if emb is None else {m: float(emb[m] @ ref[m]) for m in FACE_MODELS},
                                  "lpips_to_input": lp(o, ins[arm])})
                if i == 0 and k == 0:
                    examples[e] = outs
        del edit
        if dev == "cuda":
            torch.cuda.empty_cache()
        print(f"[{e}] {len(faces_in) * cfg['tries'] * len(ARMS)} edits in {time.time() - t0:.0f} s", flush=True)

    if examples and a.examples:
        x8, ins = faces_in[0][0], faces_in[0][1]
        rows = [np.concatenate([ins[arm] for arm in ARMS], 1)] + [np.concatenate(examples[e], 1) for e in editors]
        Image.fromarray(np.concatenate(rows, 0)).resize((len(ARMS) * 192, len(rows) * 192), Image.LANCZOS).save(
            a.examples, quality=90)
        print("example grid (rows: inputs, then one row per editor; columns:", ", ".join(ARMS), ") ->", a.examples)

    json.dump({"format": "keyed-cloak-edit-part/v1", "mode": a.mode, "dry_run": a.dry_run, "size": S,
               "editors": editors, "config": cfg, "settings": SETTINGS, "seed": a.seed, "amplitudes_note": J.get("note"),
               "thresholds": thr, "calibration_faces": [os.path.basename(f) for f in calib],
               "faces": [r[4] for r in faces_in], "edits": edits, "seconds": round(time.time() - t_start)},
              open(a.out, "w"))
    print(f"wrote {a.out} ({len(edits)} edits) in {time.time() - t_start:.0f} s", flush=True)


# ---------------------------------------------------------------- merge and verdict
def boot_ci(vals, B, seed=0):
    vals = np.asarray(vals, float)
    if len(vals) == 0:
        return None
    r = np.random.default_rng(seed)
    bs = vals[r.integers(0, len(vals), (B, len(vals)))].mean(1)
    return {"mean": float(vals.mean()), "ci95": [float(np.quantile(bs, 0.025)), float(np.quantile(bs, 0.975))],
            "n_faces": int(len(vals))}


def cmd_merge(a):
    parts = [json.load(open(p)) for p in a.parts]
    P0 = parts[0]
    for p in parts[1:]:
        if p["thresholds"] != P0["thresholds"] or p["calibration_faces"] != P0["calibration_faces"] \
                or p.get("settings") != P0.get("settings") \
                or [f["file"] for f in p["faces"]] != [f["file"] for f in P0["faces"]]:
            raise SystemExit("the parts used different faces or thresholds; run them with the same settings")
    thr = {m: P0["thresholds"][m]["threshold"] for m in FACE_MODELS}
    B = P0["config"]["boot"]
    edits = [e for p in parts for e in p["edits"]]
    editors = [e for p in parts for e in p["editors"]]

    def matched(ed, m):
        return ed["sim"] is not None and ed["sim"][m] >= thr[m]

    def sim0(ed, m):
        return ed["sim"][m] if ed["sim"] is not None else 0.0        # no face found: similarity 0

    out = {}
    for e in editors:
        E = [x for x in edits if x["editor"] == e]
        faces = sorted({x["face"] for x in E})
        res = {"prompts": sorted({x["prompt"] for x in E}), "edits": len(E), "arms": {}}
        for m in FACE_MODELS:
            for arm in ARMS:
                A = [x for x in E if x["arm"] == arm]
                lost = [np.mean([not matched(x, m) for x in A if x["face"] == f]) for f in faces]
                sims = [np.mean([sim0(x, m) for x in A if x["face"] == f]) for f in faces]
                best_try_kept = [any(matched(x, m) for x in A if x["face"] == f) for f in faces]
                d = res["arms"].setdefault(arm, {})
                d[m] = {"share_below_threshold": boot_ci(lost, B), "mean_similarity": boot_ci(sims, B),
                        "faces_kept_in_any_try": float(np.mean(best_try_kept)) if faces else None}
                if m == MAIN_MODEL:
                    d["detection_failures"] = float(np.mean([not x["detected"] for x in A])) if A else None
                    d["filtered_by_safety_checker"] = float(np.mean([x["filtered"] for x in A])) if A else None
                    d["lpips_to_input"] = float(np.mean([x["lpips_to_input"] for x in A])) if A else None
        v = {}
        for m in FACE_MODELS:
            g1 = res["arms"]["cloak"][m]["share_below_threshold"]
            diffs = [np.mean([sim0(x, m) for x in E if x["face"] == f and x["arm"] == "clean"])
                     - np.mean([sim0(x, m) for x in E if x["face"] == f and x["arm"] == "unlocked"]) for f in faces]
            g2 = boot_ci(diffs, B, seed=1)
            c1 = res["arms"]["clean"][m]["share_below_threshold"]
            meaningful = bool(c1 and c1["mean"] <= 0.5)        # the editor must keep most clean faces itself
            v[m] = {"G1_share_of_cloaked_edits_below_threshold": g1,
                    "G1_meaningful": meaningful,
                    "G1_pass": bool(meaningful and g1 and g1["ci95"][0] >= 0.5),
                    "G2_clean_minus_unlocked_similarity": g2,
                    "G2_pass": bool(g2 and g2["ci95"][1] <= 0.03),
                    "baseline_clean_share_below": res["arms"]["clean"][m]["share_below_threshold"]["mean"]
                    if res["arms"]["clean"][m]["share_below_threshold"] else None,
                    "noise_share_below": res["arms"]["noise"][m]["share_below_threshold"]["mean"]
                    if res["arms"]["noise"][m]["share_below_threshold"] else None}
        res["verdict"] = v
        out[e] = res

    no_edit = {}
    for arm in ARMS:
        for m in FACE_MODELS:
            s = [f["no_edit"][arm][m] for f in P0["faces"] if f["no_edit"].get(arm)]
            no_edit.setdefault(arm, {})[m] = float(np.mean(s)) if s else None
    prelim = P0["mode"] != "full" or P0["dry_run"]
    R = {"format": "keyed-cloak-edit-results/v1", "mode": P0["mode"], "dry_run": P0["dry_run"],
         "preliminary": prelim,
         "meaningful": not P0["dry_run"],
         "note": ("DRY RUN with stand-in models: numbers mean nothing" if P0["dry_run"] else
                  "quick mode: a first look only, not for the paper" if prelim else "full run"),
         "size": P0["size"], "config": P0["config"], "settings": P0.get("settings"), "seed": P0["seed"], "thresholds": P0["thresholds"],
         "fmr": FMR, "main_face_model": MAIN_MODEL, "heldout_face_model": "casia-webface",
         "amplitudes_note": P0["amplitudes_note"],
         "rules": {"G1": "share of cloaked edits below the match threshold (FMR 1e-3, no face = below); "
                         "pass if the lower end of the 95% bootstrap CI over faces >= 0.5; only meaningful "
                         "if the editor keeps at least half of the clean faces above the threshold",
                   "G2": "mean similarity of clean edits minus unlocked edits; pass if the upper end of the "
                         "95% bootstrap CI over faces <= 0.03"},
         "similarity_without_edit": no_edit,
         "faces": P0["faces"], "editors": out, "seconds_per_part": [p["seconds"] for p in parts]}
    json.dump(R, open(a.out, "w"), indent=1)
    print(f"wrote {a.out}")
    print(R["note"].upper() if prelim else "FULL RUN")
    for e, res in out.items():
        for m in FACE_MODELS:
            v = res["verdict"][m]; g1 = v["G1_share_of_cloaked_edits_below_threshold"]; g2 = v["G2_clean_minus_unlocked_similarity"]
            g1w = "PASS" if v["G1_pass"] else "fail" if v["G1_meaningful"] else "n/a (editor loses clean faces too)"
            print(f"{e:8s} {m:14s} G1 {g1w}: cloaked below {g1['mean']:.2f} "
                  f"[{g1['ci95'][0]:.2f}, {g1['ci95'][1]:.2f}] (clean {v['baseline_clean_share_below']:.2f}, "
                  f"noise {v['noise_share_below']:.2f})   G2 {'PASS' if v['G2_pass'] else 'fail'}: "
                  f"{g2['mean']:+.3f} [{g2['ci95'][0]:+.3f}, {g2['ci95'][1]:+.3f}]")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--faces-root", required=True)
    r.add_argument("--mode", choices=sorted(MODES), default="quick")
    r.add_argument("--editors", default=",".join(EDITORS))
    r.add_argument("--amps", default="amplitudes_trained.json")
    r.add_argument("--kill-faces", default="kill_faces_used.txt", help="faces the kill test used, left out here")
    r.add_argument("--n-faces", type=int, default=0)
    r.add_argument("--n-calib", type=int, default=0)
    r.add_argument("--size", type=int, default=0)
    r.add_argument("--seed", type=int, default=0)
    r.add_argument("--examples", default="", help="write a small JPEG grid of the first face's edits here")
    r.add_argument("--dry-run", action="store_true", help="stand-in editors and face models, no downloads")
    r.add_argument("--out", required=True)
    m = sub.add_parser("merge")
    m.add_argument("parts", nargs="+")
    m.add_argument("--out", default="edit_results.json")
    a = ap.parse_args()
    if a.cmd == "run":
        torch.manual_seed(a.seed)
        cmd_run(a)
    else:
        cmd_merge(a)


if __name__ == "__main__":
    main()
