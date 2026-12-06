"""Binning estável por safra: busca exaustiva sobre combinações de cortes de pré-bins.

Critério (lexicográfico): 1) menos cruzamentos entre safras, 2) maior IV agregado.
Cruzamento = em alguma safra, dois bins adjacentes invertem (ou ficam a menos de `min_gap`)
a ordem de bad rate em relação à tendência agregada.
"""
from itertools import combinations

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


def violations(n, bad, min_gap=0.0):
    """Nº de pares adjacentes (safra, bin) que quebram a monotonicidade agregada."""
    pooled = bad.sum(0) / n.sum(0)
    sign = np.sign(pooled[-1] - pooled[0]) or 1.0
    d = np.diff(bad / n, axis=1) * sign
    return int((d <= min_gap).sum())


def stable_binning(x, y, safra, n_prebins=20, max_bins=6, min_bin_pct=0.05,
                   min_bads=5, min_gap=0.0):
    # shortcut: sem tratamento de missing/special codes; remova antes e trate como bin à parte.
    cand = np.unique(np.quantile(x, np.linspace(0, 1, n_prebins + 1)[1:-1]))
    _, n0, b0 = count_table(x, y, safra, cand)
    # somas acumuladas: qualquer agrupamento de pré-bins sai por diferença, O(T*k) por candidato
    cn = np.concatenate([np.zeros((n0.shape[0], 1)), n0.cumsum(1)], axis=1)
    cb = np.concatenate([np.zeros((b0.shape[0], 1)), b0.cumsum(1)], axis=1)
    P = len(cand) + 1
    best = None
    for k in range(1, max_bins):
        for c in combinations(range(1, P), k):
            e = np.array((0, *c, P))
            n, bad = cn[:, e[1:]] - cn[:, e[:-1]], cb[:, e[1:]] - cb[:, e[:-1]]
            if (n / n.sum(1, keepdims=True) < min_bin_pct).any() or (bad < min_bads).any():
                continue
            key = (violations(n, bad, min_gap), -iv(n.sum(0), bad.sum(0)))
            if best is None or key < best[0]:
                best = (key, cand[np.array(c) - 1])
    if best is None:
        raise ValueError("nenhuma combinação respeita min_bin_pct/min_bads em todas as safras")
    (viol, neg_iv), cuts = best
    return cuts, viol, -neg_iv


def local_search_binning(x, y, safra, init_cuts, step=None, max_bins=6, min_bin_pct=0.05,
                         min_bads=5, min_gap=0.0, max_iter=500):
    """Parte de um rascunho de cortes (pode estar "furado") e melhora com movimentos locais:
    mover um corte ±step, remover um corte, ou dividir um bin com um novo corte (quartis do bin).
    Critério lexicográfico: (células que violam min_bin_pct/min_bads, cruzamentos, -IV agregado).
    """
    if step is None:
        step = (np.quantile(x, 0.95) - np.quantile(x, 0.05)) / 50
    lo, hi = x.min(), x.max()

    def score(cuts):
        _, n, bad = count_table(x, y, safra, cuts)
        if (n == 0).any():
            return (np.inf,)
        bad_cells = int((n / n.sum(1, keepdims=True) < min_bin_pct).sum() + (bad < min_bads).sum())
        return (bad_cells, violations(n, bad, min_gap), -iv(n.sum(0), bad.sum(0)))

    def neighbors(c):
        for i in range(len(c)):
            for delta in (-step, step):  # mover corte, sem atravessar os vizinhos
                v = c[i] + delta
                if (i == 0 or v > c[i - 1]) and (i == len(c) - 1 or v < c[i + 1]) and lo < v < hi:
                    yield np.r_[c[:i], v, c[i + 1:]]
            if len(c) > 1:
                yield np.delete(c, i)  # juntar dois bins
        if len(c) + 1 < max_bins:  # novo pré-bin dentro de um bin existente
            edges = np.r_[-np.inf, c, np.inf]
            for a, b in zip(edges[:-1], edges[1:]):
                inside = x[(x > a) & (x <= b)]
                for v in np.unique(np.quantile(inside, [0.25, 0.5, 0.75])) if len(inside) else []:
                    if a < v < b and v < hi:
                        yield np.sort(np.r_[c, v])

    cur = np.unique(np.asarray(init_cuts, float))
    cur_s = score(cur)
    for _ in range(max_iter):
        best = min(((score(c), c) for c in neighbors(cur)), key=lambda t: t[0], default=None)
        if best is None or best[0] >= cur_s:
            break
        cur_s, cur = best
    if cur_s[0]:
        raise ValueError("busca local não achou binning que respeite min_bin_pct/min_bads em todas as safras")
    return cur, cur_s[1], -cur_s[2]


if __name__ == "__main__":
    # Dados sintéticos: risco cai com renda, mas o nível e a inclinação derivam por safra + ruído.
    rng = np.random.default_rng(0)
    T, m = 12, 4000
    safra = np.repeat(np.arange(T), m)
    x = rng.lognormal(8, 0.6, T * m).round(-1)
    drift = rng.normal(0, 0.4, T)[safra]
    slope = 1.0 + rng.normal(0, 0.3, T)[safra]
    logit = -1.5 - slope * (np.log(x) - 8) / 0.6 + drift + 0.8 * np.sin(np.log(x) * 6)
    y = (rng.random(T * m) < 1 / (1 + np.exp(-logit))).astype(float)

    train, oot = safra < 9, safra >= 9

    def report(name, cuts):
        for tag, mask in (("treino", train), ("OOT", oot)):
            _, n, bad = count_table(x[mask], y[mask], safra[mask], np.asarray(cuts))
            print(f"{name:28s} {tag:6s} bins={len(cuts)+1} IV={iv(n.sum(0, keepdims=True), bad.sum(0, keepdims=True)):.3f}"
                  f" cruzamentos={violations(n, bad)}")

    from optbinning import OptimalBinning
    ob = OptimalBinning(max_n_bins=6, min_bin_size=0.05).fit(x[train], y[train])
    report("OptimalBinning (sem trend)", ob.splits)
    ob = OptimalBinning(max_n_bins=6, min_bin_size=0.05, monotonic_trend="auto_asc_desc").fit(x[train], y[train])
    report("OptimalBinning (monotônico)", ob.splits)

    from optbinning.binning.uncertainty import SBOptimalBinning
    sb = SBOptimalBinning(max_n_bins=6, min_bin_size=0.05, monotonic_trend="descending")
    sb.fit([x[safra == t] for t in range(9)], [y[safra == t] for t in range(9)])
    report("SBOptimalBinning (ideia 3)", sb.splits)

    cuts, viol, best_iv = stable_binning(x[train], y[train], safra[train])
    report("Força bruta (ideia 4)", cuts)
    cuts_gap, *_ = stable_binning(x[train], y[train], safra[train], min_gap=0.01)
    report("Força bruta, gap>=1pp", cuts_gap)

    assert viol == violations(*count_table(x[train], y[train], safra[train], cuts)[1:])
    print("cortes força bruta:", cuts)
