"""Détecteurs et GAN (PyTorch).

- Détecteurs non supervisés entraînés sur le trafic honnête : règles de plausibilité,
  Isolation Forest, autoencodeur, critique d'un GAN (classique ou WGAN-GP).
- GAN conditionnel pour générer des fenêtres d'attaque et pallier le manque d'exemples.
- Détecteur supervisé (réseau de neurones) et attaque d'évasion PGD pour mesurer sa robustesse.
"""

from __future__ import annotations

import numpy as np
import torch
from sklearn.ensemble import IsolationForest
from torch import nn

torch.set_num_threads(4)


def _mlp(i, o, h=128, out_act=None):
    layers = [nn.Linear(i, h), nn.LeakyReLU(0.2), nn.Linear(h, h), nn.LeakyReLU(0.2), nn.Linear(h, o)]
    return nn.Sequential(*layers, *( [out_act] if out_act else []))


def _batches(n, bs, gen):
    return torch.randperm(n, generator=gen).split(bs)


# ---------- Non supervisé ----------

class RuleDetector:
    """Seuils de plausibilité (centile 99,5 du trafic honnête) sur chaque erreur de cohérence."""

    def fit(self, X):
        self.thr = np.percentile(X.reshape(-1, X.shape[-1]), 99.5, axis=0)
        return self

    def score(self, X):
        return (X / (self.thr + 1e-6)).max(axis=(1, 2))


class IForestDetector:
    def fit(self, X):
        self.m = IsolationForest(n_estimators=300, random_state=0).fit(X.reshape(len(X), -1))
        return self

    def score(self, X):
        return -self.m.score_samples(X.reshape(len(X), -1))


class AutoencoderDetector:
    def fit(self, X, epochs=40, seed=0):
        torch.manual_seed(seed)
        d = X[0].size
        self.net = nn.Sequential(_mlp(d, 8, 64), _mlp(8, d, 64))
        opt = torch.optim.Adam(self.net.parameters(), 1e-3)
        xt = torch.tensor(X.reshape(len(X), -1))
        gen = torch.Generator().manual_seed(seed)
        for _ in range(epochs):
            for b in _batches(len(xt), 128, gen):
                opt.zero_grad()
                nn.functional.mse_loss(self.net(xt[b]), xt[b]).backward()
                opt.step()
        return self

    def score(self, X):
        with torch.no_grad():
            xt = torch.tensor(X.reshape(len(X), -1))
            return ((self.net(xt) - xt) ** 2).mean(1).numpy()


class GANDetector:
    """GAN entraîné sur le trafic honnête ; le score d'anomalie est donné par le discriminateur
    (approche VehiGAN). kind = 'gan' (perte BCE) ou 'wgan-gp' (Wasserstein + pénalité de gradient)."""

    def __init__(self, kind="wgan-gp", z=16):
        self.kind, self.z = kind, z

    def fit(self, X, epochs=60, seed=0):
        torch.manual_seed(seed)
        d = X[0].size
        self.G = _mlp(self.z, d)
        self.D = _mlp(d, 1, out_act=None)
        og = torch.optim.Adam(self.G.parameters(), 2e-4, betas=(0.5, 0.9))
        od = torch.optim.Adam(self.D.parameters(), 2e-4, betas=(0.5, 0.9))
        xt = torch.tensor(X.reshape(len(X), -1))
        gen = torch.Generator().manual_seed(seed)
        bce = nn.BCEWithLogitsLoss()
        for _ in range(epochs):
            for b in _batches(len(xt), 128, gen):
                real = xt[b]
                fake = self.G(torch.randn(len(b), self.z))
                od.zero_grad()
                if self.kind == "gan":
                    ld = bce(self.D(real), torch.ones(len(b), 1)) + bce(self.D(fake.detach()), torch.zeros(len(b), 1))
                else:
                    eps = torch.rand(len(b), 1)
                    mix = (eps * real + (1 - eps) * fake.detach()).requires_grad_(True)
                    grad = torch.autograd.grad(self.D(mix).sum(), mix, create_graph=True)[0]
                    gp = ((grad.norm(2, dim=1) - 1) ** 2).mean()
                    ld = self.D(fake.detach()).mean() - self.D(real).mean() + 10 * gp
                ld.backward()
                od.step()
                og.zero_grad()
                fake = self.G(torch.randn(len(b), self.z))
                lg = bce(self.D(fake), torch.ones(len(b), 1)) if self.kind == "gan" else -self.D(fake).mean()
                lg.backward()
                og.step()
        return self

    def score(self, X):
        with torch.no_grad():
            return -self.D(torch.tensor(X.reshape(len(X), -1))).squeeze(1).numpy()


# ---------- GAN conditionnel : génération d'attaques ----------

class ConditionalWGAN:
    """WGAN-GP conditionné par le type d'attaque : génère des fenêtres d'attaque réalistes."""

    def __init__(self, n_classes, z=16):
        self.k, self.z = n_classes, z

    def fit(self, X, y, epochs=200, seed=0):
        torch.manual_seed(seed)
        d = X[0].size
        self.shape = X.shape[1:]
        self.G = _mlp(self.z + self.k, d)
        self.D = _mlp(d + self.k, 1)
        og = torch.optim.Adam(self.G.parameters(), 2e-4, betas=(0.5, 0.9))
        od = torch.optim.Adam(self.D.parameters(), 2e-4, betas=(0.5, 0.9))
        xt = torch.tensor(X.reshape(len(X), -1))
        yt = nn.functional.one_hot(torch.tensor(y), self.k).float()
        gen = torch.Generator().manual_seed(seed)
        for _ in range(epochs):
            for b in _batches(len(xt), 64, gen):
                c = yt[b]
                fake = self.G(torch.cat([torch.randn(len(b), self.z), c], 1))
                eps = torch.rand(len(b), 1)
                mix = (eps * xt[b] + (1 - eps) * fake.detach()).requires_grad_(True)
                grad = torch.autograd.grad(self.D(torch.cat([mix, c], 1)).sum(), mix, create_graph=True)[0]
                ld = (self.D(torch.cat([fake.detach(), c], 1)).mean() - self.D(torch.cat([xt[b], c], 1)).mean()
                      + 10 * ((grad.norm(2, dim=1) - 1) ** 2).mean())
                od.zero_grad()
                ld.backward()
                od.step()
                fake = self.G(torch.cat([torch.randn(len(b), self.z), c], 1))
                lg = -self.D(torch.cat([fake, c], 1)).mean()
                og.zero_grad()
                lg.backward()
                og.step()
        return self

    def sample(self, label: int, n: int) -> np.ndarray:
        with torch.no_grad():
            c = nn.functional.one_hot(torch.full((n,), label), self.k).float()
            x = self.G(torch.cat([torch.randn(n, self.z), c], 1)).numpy()
        return np.maximum(x, 0).reshape(n, *self.shape).astype(np.float32)  # descripteurs >= 0


# ---------- Supervisé + robustesse ----------

class SupervisedDetector:
    """Réseau de neurones binaire (attaque / honnête) sur les fenêtres de descripteurs."""

    def fit(self, X, y, epochs=40, seed=0, adversarial_eps=0.0):
        torch.manual_seed(seed)
        d = X[0].size
        self.net = _mlp(d, 1, 64)
        opt = torch.optim.Adam(self.net.parameters(), 1e-3)
        xt = torch.tensor(X.reshape(len(X), -1))
        yt = torch.tensor(y, dtype=torch.float32)[:, None]
        pos = yt.mean().clamp(min=1e-3)
        loss_fn = nn.BCEWithLogitsLoss(pos_weight=(1 - pos) / pos)
        gen = torch.Generator().manual_seed(seed)
        for _ in range(epochs):
            for b in _batches(len(xt), 128, gen):
                xb = xt[b]
                if adversarial_eps > 0:  # entraînement adverse : on ajoute les versions « évasives » des attaques
                    xb = torch.cat([xb, self._pgd(xb[yt[b, 0] == 1], adversarial_eps)])
                    yb = torch.cat([yt[b], torch.ones(int((yt[b] == 1).sum()), 1)])
                else:
                    yb = yt[b]
                opt.zero_grad()
                loss_fn(self.net(xb), yb).backward()
                opt.step()
        return self

    def _pgd(self, x, eps, steps=10):
        """Évasion : l'attaquant réduit ses incohérences (descripteurs) d'au plus eps, pour faire
        baisser le score d'attaque. Les descripteurs restent >= 0."""
        if len(x) == 0:
            return x
        delta = torch.zeros_like(x, requires_grad=True)
        for _ in range(steps):
            score = self.net(torch.clamp(x + delta, min=0)).sum()
            g, = torch.autograd.grad(score, delta)
            with torch.no_grad():
                delta -= (eps / 4) * g.sign()
                delta.clamp_(-eps, 0)  # il ne peut que « lisser » ses erreurs, pas en ajouter
        return torch.clamp(x + delta, min=0).detach()

    def score(self, X):
        with torch.no_grad():
            return torch.sigmoid(self.net(torch.tensor(X.reshape(len(X), -1)))).squeeze(1).numpy()

    def evade(self, X, eps):
        return self._pgd(torch.tensor(X.reshape(len(X), -1)), eps).numpy().reshape(X.shape)
