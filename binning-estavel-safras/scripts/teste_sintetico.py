"""Teste rápido com dados sintéticos (12 safras com drift). Confere que os métodos rodam."""
import numpy as np
from optbinning import OptimalBinning

from metricas import count_table, iv, violations
from metodo_3_sboptimalbinning import sb_optbinning
from metodo_4_forca_bruta import forca_bruta
from metodo_4b_busca_local import busca_local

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

ob = OptimalBinning(max_n_bins=6, min_bin_size=0.05).fit(x[train], y[train])
report("OptimalBinning (sem trend)", ob.splits)
ob = OptimalBinning(max_n_bins=6, min_bin_size=0.05, monotonic_trend="auto_asc_desc").fit(x[train], y[train])
report("OptimalBinning (monotônico)", ob.splits)

report("SBOptimalBinning (3)", sb_optbinning(x[train], y[train], safra[train], "descending"))

cuts, viol, best_iv = forca_bruta(x[train], y[train], safra[train])
report("Força bruta (4)", cuts)
cuts_gap, *_ = forca_bruta(x[train], y[train], safra[train], min_gap=0.01)
report("Força bruta, gap>=1pp (4)", cuts_gap)
report("Busca local, rascunho quintis (4b)", busca_local(x[train], y[train], safra[train], np.quantile(x[train], [.2, .4, .6, .8]))[0])

assert viol == violations(*count_table(x[train], y[train], safra[train], cuts)[1:])
print("cortes força bruta:", cuts)
