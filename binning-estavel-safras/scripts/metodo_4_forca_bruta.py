"""Método 4: força bruta.

Gera pré-bins por quantil e testa TODAS as combinações de agrupamento (até max_bins).
Contagens acumuladas por safra x pré-bin: cada candidato custa uma subtração.
Critério lexicográfico: 1) menos cruzamentos entre safras, 2) maior IV agregado.
"""
from itertools import combinations

import numpy as np

from metricas import count_table, iv, too_small, violations


def forca_bruta(x, y, safra, n_prebins=20, max_bins=6, min_bin_pct=0.05,
                min_bads=20, min_gap=0.0):
    """Testa todas as combinações de cortes sobre uma grade de pré-bins por quantil.

    x, y, safra: arrays 1D do mesmo tamanho (y binário 0/1). Sem missing.
    n_prebins: tamanho da grade de candidatos. max_bins: máximo de bins.
    min_bin_pct, min_bads: tamanho mínimo de cada bin na base agregada.
    min_gap: distância mínima de taxa entre bins vizinhos em cada safra.
    Retorna (cortes, cruzamentos no treino, IV agregado). Explicação completa: ALGORITMOS.md.
    """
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
            if too_small(n, bad, min_bin_pct, min_bads):
                continue
            key = (violations(n, bad, min_gap), -iv(n.sum(0), bad.sum(0)))
            if best is None or key < best[0]:
                best = (key, cand[np.array(c) - 1])
    if best is None:
        raise ValueError("nenhuma combinação respeita min_bin_pct/min_bads")
    (viol, neg_iv), cuts = best
    return cuts, viol, -neg_iv
