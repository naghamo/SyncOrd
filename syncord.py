"""SyncOrd: synchronized training of an ordinal contrastive encoder and a monotone ordinal classifier.

Training alternates encoder phases, in which only the encoder and its projection head are trained with a contrastive
loss, and classification phases, in which only a linear classifier on the encoder features is trained with SLACE_prox.
A phase ends at the plateau of its signal, when the scaled change per epoch stays below eps for k consecutive epochs,
or at its fallback length. At every switch, the encoder is rolled back to its highest validation rho_emb so far, and
multi-sync also rolls the classifier back to its best epoch on the current encoder. Six variants:

  Single-SyncOrd  one encoder phase, then one classification phase   W: weight trigger (spectral alpha)
  Multi-SyncOrd   encoder and classification phases that alternate   V: validation trigger (rho_emb, AMAE)
                                                                      F: fixed phase lengths, no signal

Usage:  python syncord.py --features feats.npz --variant MW --loss scol --seed 42 [--norm-key adience@dinov2]
        feats.npz holds X [n, d] (frozen backbone features), y [n] (grades 0..K-1), and optionally group [n]
        (source IDs, such as patients).
"""
import argparse, json, math
from dataclasses import dataclass
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.stats import spearmanr
from losses import SLACEProx, EUCLIDEAN, make_contrastive


# ------------------------------------------------------------------------------------------ variants
@dataclass(frozen=True)
class Variant:
    multi: bool                   # Multi-SyncOrd (alternating phases) or Single-SyncOrd (one switch)
    sig_enc: str                  # encoder-phase trigger: "w_alpha" | "emb_rho" | "fixed"
    eps_enc: float
    k_enc: int
    sig_cls: str = "fixed"        # classification-phase trigger (multi-sync): "w_alpha" | "monitor" | "fixed"
    eps_cls: float = 0.0
    k_cls: int = 0
    sched: str = ""               # how eps and k change with the phase index n: "B:g" or "S:g:EC:EC" (see eps_k)
    caps: tuple = (0, 0)          # fallbacks (encoder, classifier), which shrink with n under sched
    phase_norm: bool = False      # multi-sync: the scale is the phase's own largest change over its epochs 2-5
    close_cls: int = 0            # the last close_cls epochs are always a classification phase
    guide: float = 0.0            # encoder batches are sampled with weight 1 + guide * |y_hat - y| / (K - 1)


VARIANTS = {
    "SW": Variant(False, "w_alpha", 0.131917, 2, caps=(90, 0)),
    "SV": Variant(False, "emb_rho", 0.0466546, 2, caps=(90, 0)),
    "SF": Variant(False, "fixed", 0.0, 90),
    "MW": Variant(True, "w_alpha", 1.11731, 5, "w_alpha", 0.313502, 4, "B:-0.5", (30, 30), True, 10, 4.0),
    "MV": Variant(True, "emb_rho", 0.373559, 9, "monitor", 0.812408, 6, "S:0.5:gs:gg", (30, 30), True, 10, 4.0),
    "MF": Variant(True, "fixed", 0.0, 30, "fixed", 0.0, 30, "B:0.5", (0, 0), False, 10, 4.0),
}
EPOCHS, BATCH, LR_ENC, LR_CLS, WD = 120, 256, 3e-4, 1e-3, 1e-4


def eps_k(v: Variant, enc: bool, n: int):
    """Threshold eps, patience k, and fallback of the n-th phase (from 0) of this type."""
    eps, k = (v.eps_enc, v.k_enc) if enc else (v.eps_cls, v.k_cls)
    g_cap = 0.0
    if v.sched:
        f = v.sched.split(":"); g = float(f[1])
        if f[0] == "B":                                   # eps * (1+n)^g and k * (1+n)^-g
            eps, k = eps * (1 + n) ** g, max(1, math.ceil(k * (1 + n) ** (-g)))
            g_cap = g
        else:                                             # "S": per phase type, eps and k grow (g) or shrink (s) by |g|
            s = f[2] if enc else f[3]; se, sk = (1 if s[0] == "g" else -1), (1 if s[1] == "g" else -1)
            eps, k = eps * (1 + n) ** (se * abs(g)), max(1, math.ceil(k * (1 + n) ** (sk * abs(g))))
            g_cap = -abs(g)
    L = v.caps[0 if enc else 1]
    return eps, k, (math.ceil(L * (1 + n) ** g_cap) if L else 0)


# ------------------------------------------------------------------------------------------ model and signals
class Net(nn.Module):
    """Encoder trained on frozen backbone features, with h = MLP(x) and z = proj(h), L2-normalized for the cosine
    losses. The classifier is linear on h."""

    def __init__(self, d_in: int, K: int, spherical: bool, hidden: int = 256, proj: int = 64):
        super().__init__()
        self.backbone = nn.Sequential(nn.Linear(d_in, hidden), nn.LayerNorm(hidden), nn.GELU(),
                                      nn.Linear(hidden, hidden), nn.GELU())
        self.proj = nn.Linear(hidden, proj)
        self.cls = nn.Linear(hidden, K)
        self.spherical = spherical

    def forward(self, x):
        h = self.backbone(x); z = self.proj(h)
        return (F.normalize(z, dim=1) if self.spherical else z), self.cls(h)

    def params(self, enc: bool):
        return list(self.backbone.parameters()) + list(self.proj.parameters()) if enc else list(self.cls.parameters())


def emb_rho(z, y, max_n: int = 1200) -> float:
    """Ordinality of the embedding, the Spearman correlation between pairwise distances and grade gaps, on a fixed
    subsample. It is NaN for a collapsed embedding."""
    if len(y) > max_n:
        i = torch.randperm(len(y), generator=torch.Generator().manual_seed(0))[:max_n].to(z.device); z, y = z[i], y[i]
    iu = torch.triu_indices(len(y), len(y), 1, device=z.device)
    r = spearmanr(torch.cdist(z.float(), z.float())[iu[0], iu[1]].cpu().numpy(),
                  (y[:, None] - y[None]).abs()[iu[0], iu[1]].cpu().numpy()).correlation
    return float(r)


def amae(logits, y, K) -> float:
    p = logits.argmax(1)
    return float(torch.stack([(p[y == c] - c).abs().float().mean() for c in range(K) if (y == c).any()]).mean())


def spectral_alpha(mats) -> float:
    """Mean Hill estimate of the power-law exponent of the eigenvalue spectrum of W^T W (largest half)."""
    al = []
    for W in mats:
        lam = torch.linalg.svdvals(W.detach().float()).pow(2).sort(descending=True).values
        tail = lam[:max(len(lam) // 2, 2)]
        al.append(1.0 + len(tail) / float(torch.log(tail / tail[-1]).sum().clamp_min(1e-8)))
    return float(np.mean(al))


class Signal:
    """Change |S_t - S_{t-1}| of the trigger signal, None at the first epoch of a phase."""

    def __init__(self):
        self.prev = None

    def delta(self, sig, net, enc, zv, lv, yv, K, monitor):
        if sig == "w_alpha":
            cur = spectral_alpha([q for q in net.params(enc) if q.dim() == 2])
        elif sig == "emb_rho":
            n = min(len(yv), 1500); cur = emb_rho(zv[:n], yv[:n])
        else:                                             # "monitor": validation AMAE, or MAE on balanced data
            cur = amae(lv, yv, K) if monitor == "amae" else float((lv.argmax(1) - yv).abs().float().mean())
        prev, self.prev = self.prev, cur
        return None if prev is None else abs(cur - prev)


# ------------------------------------------------------------------------------------------ data
def split(y, seed, group=None):
    """Stratified 60/20/20 split, disjoint by source when groups are given. The validation split is halved: training
    (triggers and rollback) reads the first half, and the second half is held out for tuning."""
    rng, n = np.random.default_rng(seed), len(y)
    if group is not None:
        ug = rng.permutation(np.unique(group)); cnt = dict(zip(*np.unique(group, return_counts=True)))
        te_g, va_g, f = set(), set(), 0
        for u in ug:
            if f < 0.2 * n: te_g.add(u)
            elif f < 0.4 * n: va_g.add(u)
            else: break
            f += cnt[u]
        te, va = np.where(np.isin(group, list(te_g)))[0], np.where(np.isin(group, list(va_g)))[0]
        tr = np.where(~np.isin(group, list(te_g | va_g)))[0]
    else:
        tr, va, te = [], [], []
        for c in np.unique(y):
            i = np.where(y == c)[0]; rng.shuffle(i); a, b = int(0.6 * len(i)), int(0.8 * len(i))
            tr += list(i[:a]); va += list(i[a:b]); te += list(i[b:])
        tr, va, te = map(np.array, (tr, va, te))
    r2, sig, sel = np.random.default_rng(10_000 + seed), [], []
    for c in np.unique(y[va]):
        i = va[y[va] == c].copy(); r2.shuffle(i); h = (len(i) + 1) // 2; sig += list(i[:h]); sel += list(i[h:])
    return tr, np.array(sorted(sig)), np.array(sorted(sel)), te


# ------------------------------------------------------------------------------------------ SyncOrd
def train(X, y, K, variant: str, loss: str, seed: int, norm=None, group=None, device=None, epochs=EPOCHS):
    """One SyncOrd run on frozen features. norm holds the fixed single-sync scales,
    {"w_alpha@enc": .., "emb_rho@enc": ..}; multi-sync scales each phase by its own changes.
    Returns the test metrics of the final model."""
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    v = VARIANTS[variant]; torch.manual_seed(seed); np.random.seed(seed)
    tr, va, _, te = split(y, seed, group)
    mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-8
    Xs, yt = torch.tensor((X - mu) / sd, dtype=torch.float32, device=device), torch.tensor(y, device=device)
    monitor = "amae" if (lambda c: c.max() / max(c.min(), 1))(np.bincount(y, minlength=K)) >= 5 else "mae"
    net = Net(X.shape[1], K, spherical=loss not in EUCLIDEAN).to(device)
    ctr = make_contrastive(loss, K, net.proj.out_features).to(device)
    cls = SLACEProx(np.bincount(y[tr], minlength=K)).to(device)
    opt = torch.optim.Adam([{"params": net.params(True) + list(ctr.parameters()), "lr": LR_ENC},
                            {"params": net.params(False), "lr": LR_CLS}], weight_decay=WD)
    snap = lambda enc: [q.detach().clone() for q in net.params(enc)]
    def load(enc, state):
        with torch.no_grad():
            for q, s in zip(net.params(enc), state): q.copy_(s)

    st = dict(enc=True, n_enc=1, n_cls=0, in_phase=0, stable=0, closed=False, w=None, D=[], scale=None,
              rb=None, rb_best=None, rb_ver=0, rbc=None, rbc_best=None, rbc_ver=None)
    sig, switches, tr_t = Signal(), [], torch.tensor(tr, device=device)

    def switch(reason, ep):
        enc = st["enc"]; switches.append((ep + 1, "enc->cls" if enc else "cls->enc", reason))
        if enc:                                           # rollback to the highest validation rho_emb so far
            if st["rb"] is not None: load(True, st["rb"])
            if not v.multi: st.update(rb=None, rb_best=None)
            elif st["rbc_ver"] is not None and st["rbc_ver"] != st["rb_ver"]:
                st.update(rbc=None, rbc_best=None, rbc_ver=None)   # a new encoder: the best classifier is tracked anew
        else:                                             # multi-sync: the classifier with the best validation monitor
            if st["rbc"] is not None: load(False, st["rbc"])
        st.update(enc=not enc, in_phase=0, stable=0, D=[], scale=None)
        st["n_enc" if st["enc"] else "n_cls"] += 1
        sig.prev = None
        if st["enc"] and v.guide:                         # batches weighted by the classifier error
            with torch.no_grad():
                net.eval(); yh = net(Xs[tr_t])[1].argmax(1)
                st["w"] = (1.0 + v.guide * (yh - yt[tr_t]).abs().float() / max(K - 1, 1)).cpu()

    for ep in range(epochs):
        enc = st["enc"]
        for q in net.params(True): q.requires_grad_(enc)
        for q in net.params(False): q.requires_grad_(not enc)
        net.train()
        order = (torch.multinomial(st["w"], len(tr), replacement=True) if enc and st["w"] is not None
                 else torch.randperm(len(tr))).to(device)
        for i in range(0, len(tr), BATCH):
            idx = tr_t[order[i:i + BATCH]]
            if len(idx) < 8: continue
            opt.zero_grad(set_to_none=True)
            z, logits = net(Xs[idx])
            (ctr(z, yt[idx]) if enc else cls(logits, yt[idx])).backward(); opt.step()

        net.eval()
        with torch.no_grad():                             # validation signals
            zv, lv = net(Xs[va]); yv = yt[va]
            m = amae(lv, yv, K) if monitor == "amae" else float((lv.argmax(1) - yv).abs().float().mean())
            if not st["closed"]:
                if enc:                                   # candidates for the rollback
                    r = emb_rho(zv, yv)
                    if st["rb_best"] is None or r > st["rb_best"] + 1e-6:
                        st.update(rb_best=r, rb=snap(True), rb_ver=st["rb_ver"] + 1)
                elif st["rbc_best"] is None or m < st["rbc_best"] - 1e-9:
                    st.update(rbc_best=m, rbc=snap(False), rbc_ver=st["rb_ver"])
            if v.multi and v.close_cls and not st["closed"] and epochs - (ep + 1) <= v.close_cls:
                if enc: switch("closing", ep)             # the closing classification phase, with no switch after it
                st["closed"] = True
            if st["closed"] or (not v.multi and not enc):
                continue

            n_ph = (st["n_enc"] if enc else st["n_cls"]) - 1          # index of the current phase of this kind
            eps, k, cap = eps_k(v, enc, n_ph)
            s_name = v.sig_enc if enc else v.sig_cls
            st["in_phase"] += 1
            if s_name == "fixed":
                st["stable"] = st["in_phase"]
            else:
                D = sig.delta(s_name, net, enc, zv, lv, yv, K, monitor)
                if D is not None and v.phase_norm:        # the phase's own scale, its largest change over epochs 2-5
                    st["D"].append(D)
                    if len(st["D"]) == 4:
                        st["scale"] = max(st["D"]) or 1.0; s = 0
                        for x in st["D"]: s = s + 1 if x / st["scale"] < eps else 0
                        st["stable"] = s
                    elif len(st["D"]) > 4:
                        st["stable"] = st["stable"] + 1 if D / st["scale"] < eps else 0
                elif D is not None:                       # fixed scale per dataset and backbone
                    nz = (norm or {}).get(f"{s_name}@{'enc' if enc else 'cls'}") or 1.0
                    st["stable"] = st["stable"] + 1 if D / nz < eps else 0
            plateau = st["stable"] >= k
            if plateau or (cap and st["in_phase"] >= cap):
                switch("fixed" if s_name == "fixed" else "signal" if plateau else "fallback", ep)

    net.eval()
    with torch.no_grad():                                 # the final model, with no checkpoint selection
        zt, lt = net(Xs[te]); yte = yt[te]
        return dict(amae=amae(lt, yte, K), mae=float((lt.argmax(1) - yte).abs().float().mean()),
                    acc=float((lt.argmax(1) == yte).float().mean()), rho_emb=np.nan_to_num(emb_rho(zt, yte)), switches=switches)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", required=True); ap.add_argument("--variant", choices=list(VARIANTS), default="MW")
    ap.add_argument("--loss", choices=["scol", "ocl", "mmnp", "conord", "rnc"], default="scol")
    ap.add_argument("--seed", type=int, default=42); ap.add_argument("--epochs", type=int, default=EPOCHS)
    ap.add_argument("--norm-key", default="", help="entry of normalizers.json (scales of the single-sync triggers)")
    a = ap.parse_args()
    d = np.load(a.features); X, y = d["X"].astype(np.float32), d["y"].astype(np.int64)
    norm = json.loads((Path(__file__).parent / "normalizers.json").read_text()).get(a.norm_key) if a.norm_key else None
    out = train(X, y, int(y.max()) + 1, a.variant, a.loss, a.seed, norm, d["group"] if "group" in d.files else None,
                "cuda" if torch.cuda.is_available() else "cpu", a.epochs)
    print(json.dumps(out))
