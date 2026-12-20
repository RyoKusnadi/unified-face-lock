"""Cloak variants for the Dec 17 pilot.

All variants keep the key-unlock property: the platform recomputes the exact pattern
from the key (and, for masked variants, a stored gain map of one byte per 24 x 24 cell)
and subtracts it inside the face box.

  delta = (eps_levels / 8) * EPS8 * g * tanh(field / EPS8),   EPS8 = 8 grey levels
  field = sum of keyed Gabor waves (positions and kinds from the key tree) times amplitudes
  g     = 1 everywhere, or a texture gain map (masked variants): per 24 x 24 cell, the
          standard deviation of luminance over 16 grey levels, clipped to [0.25, 1],
          stored as one byte per cell and upsampled bilinearly (less energy on smooth skin)

Variants:
  V0_base8        the v14 cloak (trained amplitudes, 8 levels)
  V1_base4        the v14 cloak at half amplitude (4 levels)
  V2_mask8        v14 amplitudes with the texture gain map
  V3_mask8_lp     gain map, amplitudes retrained with an LPIPS penalty (weight 1)
  V4_lowf8_lp     gain map, a LOW-frequency wave bank (0.03/0.06/0.1 cycles per pixel, sigma 16,
                  radius 48, cells of 48), retrained with the LPIPS penalty; aims at features a
                  denoiser cannot strip without removing image content
  V5_mask8_lp_pur as V3, plus a term that keeps the cloak's effect after the v14 adaptive
                  purifier (EOT through a purifier in the loop)
"""
import json, math, os
import numpy as np
import torch
import torch.nn.functional as F
import cloak_layout as CL

EPS8 = 16 / 255
BANKS = {"base": dict(cell=24, per_cell=6, radius=24, sigma=8.0, orientations=8, freqs=[0.1, 0.2, 0.3], phases=8),
         "lowf": dict(cell=48, per_cell=6, radius=48, sigma=16.0, orientations=8, freqs=[0.03, 0.06, 0.1], phases=8)}
GAIN = dict(cell=24, ref_levels=16.0, lo=0.25)
VARIANTS = {
    "V0_base8": dict(bank="base", eps_levels=8, mask=False, amps="v14"),
    "V1_base4": dict(bank="base", eps_levels=4, mask=False, amps="v14"),
    "V2_mask8": dict(bank="base", eps_levels=8, mask=True, amps="v14"),
    "V3_mask8_lp": dict(bank="base", eps_levels=8, mask=True, amps="train", init="v14", lpips_w=1.0, pur_w=0.0),
    "V4_lowf8_lp": dict(bank="lowf", eps_levels=8, mask=True, amps="train", init="random", lpips_w=1.0, pur_w=0.0),
    "V5_mask8_lp_pur": dict(bank="base", eps_levels=8, mask=True, amps="train", init="v14", lpips_w=1.0, pur_w=1.0),
}
V14_AMPS = "amplitudes_trained.json"


class Cloak:
    def __init__(self, name, dev, amps_dir="."):
        self.name, self.v, self.dev = name, VARIANTS[name], dev
        b = self.b = BANKS[self.v["bank"]]
        self.CELL, self.PER, self.R, self.SIG = b["cell"], b["per_cell"], b["radius"], b["sigma"]
        self.NK = b["orientations"] * len(b["freqs"]) * b["phases"]
        self.scale = self.v["eps_levels"] / 8
        R = self.R; t = np.arange(-R, R + 1); yy, xx = np.meshgrid(t, t, indexing="ij")
        env = np.exp(-(xx ** 2 + yy ** 2) / (2 * self.SIG ** 2))
        bank = []
        for o in range(b["orientations"]):
            th = math.pi * o / b["orientations"]
            for f in b["freqs"]:
                u = xx * math.cos(th) + yy * math.sin(th)
                for ph in range(b["phases"]):
                    bank.append(env * np.cos(2 * math.pi * (f * u + ph / b["phases"])))
        self.bank = np.stack(bank); self._kf = {}
        self.amps_path = V14_AMPS if self.v["amps"] == "v14" else os.path.join(amps_dir, f"amps_{name}.json")
        self.A = None
        if os.path.exists(self.amps_path):
            self.load_amps(self.amps_path)

    def load_amps(self, p):
        J = json.load(open(p))
        A = torch.tensor(J["amplitudes"], dtype=torch.float32, device=self.dev)
        assert A.shape == (3, self.NK), (A.shape, self.NK)
        self.A = A

    def init_amps(self):
        if self.v.get("init") == "v14":
            J = json.load(open(V14_AMPS)); return torch.tensor(J["amplitudes"], dtype=torch.float32, device=self.dev)
        return 0.01 * torch.randn(3, self.NK, device=self.dev, generator=torch.Generator(self.dev).manual_seed(5))

    def save_amps(self, A, p, note):
        json.dump({"format": "keyed-cloak-amplitudes/v1", "variant": self.name, "params": {**self.b, "eps": EPS8 * self.scale},
                   "amplitudes": A.detach().cpu().tolist(), "trained": True, "note": note}, open(p, "w"))

    def _P(self, S):
        return -(-S // self.CELL) * self.CELL + 2 * self.R

    def _kfP(self, P):
        if P not in self._kf:
            R = self.R; kpad = np.zeros((self.NK, P, P), np.float32); kpad[:, :2 * R + 1, :2 * R + 1] = self.bank
            self._kf[P] = torch.fft.rfft2(torch.tensor(np.roll(kpad, (-R, -R), (1, 2)), device=self.dev))
        return self._kf[P]

    def key_layout(self, pkey, S):
        return np.array(CL.layout_from_photo_key(pkey, S, S, self.CELL, self.PER, self.NK), dtype=np.int64)

    def random_layouts(self, B, S, rng):
        """Same distribution as the key tree (per cell, PER_CELL x (row, col, kind) uniform); for attacker data."""
        G = -(-S // self.CELL)
        cy, cx = np.meshgrid(np.arange(G), np.arange(G), indexing="ij")
        cy = np.repeat(cy.ravel(), self.PER); cx = np.repeat(cx.ravel(), self.PER); n = len(cy)
        return [np.stack([cy * self.CELL + rng.integers(0, self.CELL, n), cx * self.CELL + rng.integers(0, self.CELL, n),
                          rng.integers(0, self.NK, n)], 1) for _ in range(B)]

    def fields(self, lays, S, A=None, chunk=32):
        """(B, 3, S, S) wave fields for a list of layouts; differentiable in A."""
        A = self.A if A is None else A
        P = self._P(S); kf = self._kfP(P); R = self.R; B = len(lays)
        bi = torch.tensor(np.concatenate([np.full(len(l), i) for i, l in enumerate(lays)]), device=self.dev)
        L = torch.tensor(np.concatenate(lays), device=self.dev)
        out = None
        for k0 in range(0, self.NK, chunk):
            k1 = min(self.NK, k0 + chunk); sel = (L[:, 2] >= k0) & (L[:, 2] < k1)
            imp = torch.zeros(B, k1 - k0, P, P, device=self.dev)
            imp.index_put_((bi[sel], L[sel, 2] - k0, L[sel, 0] + R, L[sel, 1] + R), torch.ones(int(sel.sum()), device=self.dev), accumulate=True)
            Fi = torch.fft.rfft2(imp) * kf[k0:k1]
            t = torch.einsum("ck,bkhw->bchw", A[:, k0:k1].to(torch.complex64), Fi)
            out = t if out is None else out + t
            del imp, Fi
        return torch.fft.irfft2(out, s=(P, P))[:, :, R:R + S, R:R + S]

    def gain_grid(self, x):
        """x (B,3,H,W) in [-1,1] -> stored gain grid (B,1,Gh,Gw), quantised to 1/255."""
        B, _, H, W = x.shape
        if not self.v["mask"]:
            return None
        c = GAIN["cell"]; Gh, Gw = -(-H // c), -(-W // c)
        Y = (0.299 * x[:, 0] + 0.587 * x[:, 1] + 0.114 * x[:, 2])[:, None] * 127.5
        Y = F.pad(Y, (0, Gw * c - W, 0, Gh * c - H), mode="replicate")
        m = F.avg_pool2d(Y, c); m2 = F.avg_pool2d(Y * Y, c)
        sd = (m2 - m * m).clamp_min(0).sqrt()
        g = (sd / GAIN["ref_levels"]).clamp(GAIN["lo"], 1.0)
        return (g * 255).round() / 255

    def gain_up(self, grid, H, W):
        if grid is None:
            return 1.0
        c = GAIN["cell"]; Gh, Gw = grid.shape[-2:]
        return F.interpolate(grid, size=(Gh * c, Gw * c), mode="bilinear", align_corners=False)[:, :, :H, :W]

    def delta(self, field, g):
        return self.scale * EPS8 * g * torch.tanh(field / EPS8)

    def delta_for(self, x, pkey):
        """x (3,S,S) in [-1,1]; the deployed cloak under one key. Returns (delta (3,S,S), gain grid)."""
        S = x.shape[-1]
        grid = self.gain_grid(x[None])
        d = self.delta(self.fields([self.key_layout(pkey, S)], S), self.gain_up(grid, S, S))[0]
        return d, grid
