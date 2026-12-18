"""Losses used by SyncOrd.

Classifier loss: SLACE_prox (monotone, balance-sensitive ordinal loss).
Contrastive (encoder) losses: our implementations of SCOL, OCL, MMNP, ConOrd, and RnC, following their papers.
Each contrastive loss takes the batch embedding z [B, D] and integer grades y [B].
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

_EPS = 1e-12


# ------------------------------------------------------------------------------------------ classifier loss
class SLACEProx(nn.Module):
    """SLACE_prox: accumulating probabilities over the proximity dominance, with proximity soft labels."""

    def __init__(self, class_counts, alpha: float = 1.0):
        super().__init__()
        cc = torch.as_tensor(class_counts, dtype=torch.float32).clamp_min(1e-9)
        K, n = cc.numel(), cc.sum()
        prox = torch.empty(K, K)
        for c in range(K):
            for c2 in range(K):
                mass = (cc[c] / 2 + cc[c + 1:c2 + 1].sum() if c < c2 else cc[c] / 2 if c == c2
                        else cc[c] / 2 + cc[c2:c].sum())
                prox[c, c2] = -torch.log((mass / n).clamp_min(_EPS))
        P = torch.stack([(prox[:, s].view(1, -1) >= prox[:, s].view(-1, 1)).float() for s in range(K)])
        self.register_buffer("prox", prox)
        self.register_buffer("prox_col_max", prox.max(0).values)
        self.register_buffer("P_all", P)
        self.alpha = float(alpha)

    def forward(self, logits, y):
        p = F.softmax(logits, 1).clamp_min(_EPS)
        acc = torch.bmm(self.P_all[y], p.unsqueeze(2)).squeeze(2).clamp_min(_EPS)
        dis = (self.prox_col_max[y].unsqueeze(0) - self.prox[:, y]).t()
        q = torch.exp(-self.alpha * dis)
        q = q / (q.sum(1, keepdim=True) + _EPS)
        return -(q * torch.log(acc)).sum(1).mean()


# ------------------------------------------------------------------------------------------ contrastive losses
class SCOL(nn.Module):
    """Supervised contrastive ordinal loss: cosine / tau plus the clipped ordinal margin (2/K)|y_i - y_a|."""

    def __init__(self, K: int, tau: float = 0.1, clip_max: float = 2.0):
        super().__init__()
        self.tau, self.scale, self.clip = tau, 2.0 / K, clip_max

    def forward(self, z, y):
        z = F.normalize(z, dim=1); B = z.size(0)
        D = ((y.view(-1, 1) - y.view(1, -1)).abs().float() * self.scale).clamp(0, self.clip)
        logits = z @ z.t() / self.tau + D
        eye = torch.eye(B, dtype=torch.bool, device=z.device)
        pos = (y.view(-1, 1) == y.view(1, -1)) & ~eye
        logits = logits - logits.max(1, keepdim=True).values
        log_prob = logits - torch.log((torch.exp(logits) * ~eye).sum(1, keepdim=True) + _EPS)
        n_pos = pos.sum(1); ok = n_pos > 0
        if not ok.any():
            return (z * 0).sum()
        return (-(log_prob * pos).sum(1) / n_pos.clamp_min(1))[ok].mean()


class OCL(nn.Module):
    """Ordinal contrastive loss: temperature tau / |y_i - y_n| for each negative and tau_{i,P} for the positives."""

    def __init__(self, tau: float = 0.3, eps: float = 1e-12):
        super().__init__()
        self.tau, self.eps = tau, eps

    def forward(self, z, y):
        z = F.normalize(z, dim=1); B = z.size(0); sim = z @ z.t()
        eye = torch.eye(B, dtype=torch.bool, device=z.device)
        same = y.view(1, -1) == y.view(-1, 1); pos, neg = same & ~eye, ~same
        dist = (y.view(-1, 1).float() - y.view(1, -1).float()).abs()
        ninf = torch.finfo(sim.dtype).min
        a = torch.where(neg, sim * dist / self.tau, torch.full_like(sim, ninf))            # r_in / tau_in
        log_dn = torch.logsumexp(a, 1)
        log_dnt = torch.logsumexp(a + torch.log(dist.clamp_min(self.eps) / self.tau), 1)
        tau_iP = torch.where(neg.any(1), torch.exp(log_dn - log_dnt), torch.ones_like(log_dn))
        b = torch.where(pos, sim / tau_iP.unsqueeze(1), torch.full_like(sim, ninf))
        log_den = torch.logsumexp(torch.cat([a, b], 1), 1)
        lf = torch.logaddexp(b - log_den.unsqueeze(1), torch.full_like(sim, float(torch.log(torch.tensor(self.eps)))))
        lf = torch.where(pos, lf, torch.zeros_like(sim))
        ok = pos.any(1)
        if not ok.any():
            return (z * 0).sum()
        return (-(lf.sum(1) / pos.sum(1).clamp_min(1)))[ok].mean()


class MMNP(nn.Module):
    """Multi-margin negative pairs: K-1 learnable gaps between adjacent grades set the margins of the negatives."""

    def __init__(self, K: int):
        super().__init__()
        init = 0.5 + torch.rand(K - 1, dtype=torch.float64) * 0.5
        self.raw = nn.Parameter(torch.log(torch.exp(init) - 1))                            # inverse softplus

    def forward(self, z, y):
        n = z.size(0); cos = F.cosine_similarity(z.unsqueeze(0), z.unsqueeze(1), dim=2)
        diff = (y.unsqueeze(0) - y.unsqueeze(1)).abs()
        pos = diff <= 0; neg = ~pos; pos = pos & ~torch.eye(n, dtype=torch.bool, device=z.device)
        cpos = torch.cumsum(torch.cat([torch.zeros(1, dtype=self.raw.dtype, device=z.device), F.softplus(self.raw)]), 0)
        margins = (cpos.unsqueeze(0) - cpos.unsqueeze(1)).abs()[y.unsqueeze(0).repeat(n, 1), y.unsqueeze(0).repeat(n, 1).t()]
        margins = margins.masked_fill(~neg, 0)
        S_pos = torch.where(pos, cos, torch.zeros_like(cos)); n_neg = neg.sum(1); cnt = pos * n_neg.unsqueeze(1)
        out = []
        for i0 in range(0, n, 64):
            s = slice(i0, i0 + 64)
            v = F.relu(-S_pos[s].unsqueeze(2) + cos[s].unsqueeze(1) + margins[s].unsqueeze(1))
            v = v * (pos[s].unsqueeze(2) & neg[s].unsqueeze(1))
            per_j = v.sum(2) / cnt[s].clamp(min=1)
            out.append((per_j * (cnt[s] > 0)).sum(1) / cnt[s].sum(1).clamp(min=1))
        return torch.cat(out).mean()


class ConOrd(nn.Module):
    """Contrastive order learning: weights 1/((r_i-r_j)^2+eps) against (r_i-r_j)^2, plus a center loss."""

    def __init__(self, K: int, dim: int, tau: float = 0.07, eps: float = 1e-7):
        super().__init__()
        self.tau, self.eps = tau, eps
        self.mu = nn.Parameter(torch.randn(K, dim) * 0.01)

    def forward(self, z, y):
        n = z.size(0)
        if n < 2:
            return z.sum() * 0
        z = F.normalize(z, dim=1)
        lg = -torch.cdist(z, z).pow(2) / self.tau
        e = torch.exp(lg - lg.max(1, keepdim=True).values.detach()) * ~torch.eye(n, dtype=torch.bool, device=z.device)
        g2 = (y.view(-1, 1).float() - y.view(1, -1).float()).pow(2)
        num, den = (e / (g2 + self.eps)).sum(1), (e * g2).sum(1); ok = den > 0
        loss = -(torch.log(num[ok] + 1e-30) - torch.log(den[ok])).mean() / (n - 1) if ok.any() else z.sum() * 0
        return loss + (z - self.mu[y]).pow(2).sum(1).mean()


class RnC(nn.Module):
    """Rank-N-Contrast: -log exp(s_ij/tau) / sum_{k: d(y_i,y_k) >= d(y_i,y_j)} exp(s_ik/tau), s = -L2 distance."""

    def __init__(self, tau: float = 2.0):
        super().__init__()
        self.tau = tau

    def forward(self, z, y):
        n = len(y); s = -torch.cdist(z, z) / self.tau; d = (y[:, None] - y[None]).abs().float()
        eye = torch.eye(n, dtype=torch.bool, device=z.device)
        mask = (d[:, None, :] >= d[:, :, None]) & ~eye[:, None, :]
        sr = s.masked_fill(eye, float("-inf")); mx = sr.max(1, keepdim=True).values
        den = torch.einsum("ijk,ik->ij", mask.float(), (sr - mx).exp()).clamp_min(1e-30).log() + mx
        return (-(s - den)).masked_select(~eye).mean()


EUCLIDEAN = {"mmnp", "rnc"}                     # losses on the raw projection, without L2 normalization of z


def make_contrastive(name: str, K: int, dim: int) -> nn.Module:
    return {"scol": lambda: SCOL(K), "ocl": lambda: OCL(), "mmnp": lambda: MMNP(K),
            "conord": lambda: ConOrd(K, dim), "rnc": lambda: RnC()}[name]()
