"""Métricas compartilhadas por todos os métodos.

Cruzamento = em alguma safra, dois bins vizinhos na ordem de risco agregada invertem a ordem
(ou ficam a menos de `min_gap`). Vale para relação monotônica ou não (ex.: em U).
Células safra x bin com menos de `min_n` observações não entram na contagem.
"""
import numpy as np


def count_table(x, y, safra, cuts):
    """Contagens (total, bads) por safra x bin, para cortes dados."""
    safras, s_idx = np.unique(safra, return_inverse=True)
    b_idx = np.searchsorted(cuts, x, side="right")
    n = np.zeros((len(safras), len(cuts) + 1))
    bad = np.zeros_like(n)
    np.add.at(n, (s_idx, b_idx), 1)
    np.add.at(bad, (s_idx, b_idx), y)
    return safras, n, bad


def iv(n, bad):
    good = n - bad
    pb = (bad + 0.5) / (bad.sum() + 0.5)  # +0.5: evita log(0)
    pg = (good + 0.5) / (good.sum() + 0.5)
    return float(((pg - pb) * np.log(pg / pb)).sum())


def crossings(n, bad, min_gap=0.0, min_n=30):
    """(cruzamentos, pares avaliados): pares de bins vizinhos na ordem de risco agregada,
    por safra, que invertem a ordem. Ignora células com menos de min_n observações."""
    order = np.argsort(bad.sum(0) / np.maximum(n.sum(0), 1), kind="stable")
    with np.errstate(divide="ignore", invalid="ignore"):
        r = np.where(n >= min_n, bad / n, np.nan)[:, order]
    d = np.diff(r, axis=1)
    valid = ~np.isnan(d)
    return int((d[valid] <= min_gap).sum()), int(valid.sum())


def violations(n, bad, min_gap=0.0, min_n=30):
    return crossings(n, bad, min_gap, min_n)[0]


def too_small(n, bad, min_bin_pct, min_bads):
    """Nº de bins abaixo do tamanho mínimo ou com poucos eventos/não-eventos, na base agregada."""
    N, B = n.sum(0), bad.sum(0)
    return int((N / N.sum() < min_bin_pct).sum() + (B < min_bads).sum() + (N - B < min_bads).sum())
