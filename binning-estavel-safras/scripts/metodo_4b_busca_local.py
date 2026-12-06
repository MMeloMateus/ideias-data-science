"""Método 4b: busca local a partir de um rascunho de cortes.

Movimentos: mover um corte ±step, juntar dois bins, ou dividir um bin com um novo pré-bin.
Aplica o melhor movimento até nenhum melhorar o critério.
"""
import numpy as np

from metricas import count_table, iv, too_small, violations


def busca_local(x, y, safra, init_cuts, step=None, max_bins=6, min_bin_pct=0.05,
                min_bads=20, min_gap=0.0, max_iter=500):
    """Parte de um rascunho de cortes (pode estar "furado") e melhora com movimentos locais:
    mover um corte ±step, remover um corte, ou dividir um bin com um novo corte (quartis do bin).
    Critério lexicográfico: (bins abaixo de min_bin_pct/min_bads, cruzamentos, -IV agregado).

    init_cuts: rascunho inicial (quintis, saída do OptBinning, binning manual...); pode ser inválido.
    step: passo do movimento de corte, em unidades de x (padrão: 1/50 da faixa p5–p95).
    Demais parâmetros: iguais aos da força bruta (metodo_4_forca_bruta.py).
    Retorna (cortes, cruzamentos no treino, IV agregado). Explicação completa: ALGORITMOS.md.
    """
    if step is None:
        step = (np.quantile(x, 0.95) - np.quantile(x, 0.05)) / 50
    lo, hi = x.min(), x.max()

    def score(cuts):
        _, n, bad = count_table(x, y, safra, cuts)
        return (too_small(n, bad, min_bin_pct, min_bads), violations(n, bad, min_gap), -iv(n.sum(0), bad.sum(0)))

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
        raise ValueError("busca local não achou binning que respeite min_bin_pct/min_bads")
    return cur, cur_s[1], -cur_s[2]
