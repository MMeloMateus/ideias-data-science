"""Teste real: binning estável por safra nos dados abertos do CENIPA.
Alvo: dano SUBSTANCIAL/DESTRUÍDA (vs NENHUM/LEVE). Safras: biênios do ano da ocorrência.
"""
import warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from optbinning import OptimalBinning
from optbinning.binning.uncertainty import SBOptimalBinning
from stable_binning import count_table, iv, violations, stable_binning, local_search_binning

import os, urllib.request
os.makedirs("data_cenipa", exist_ok=True)
for f in ("aeronave", "ocorrencia"):  # fonte: dados.gov.br, conjunto "CENIPA - Ocorrências Aeronáuticas"
    if not os.path.exists(f"data_cenipa/{f}.csv"):
        urllib.request.urlretrieve(f"https://dedalo.sti.fab.mil.br/dadosabertos/{f}.csv", f"data_cenipa/{f}.csv")

a = pd.read_csv("data_cenipa/aeronave.csv", sep=";", encoding="latin1")
o = pd.read_csv("data_cenipa/ocorrencia.csv", sep=";", encoding="latin1")
df = a.merge(o, left_on="codigo_ocorrencia2", right_on="codigo_ocorrencia")
df = df[df.aeronave_nivel_dano != "***"]
df["y"] = df.aeronave_nivel_dano.isin(["SUBSTANCIAL", "DESTRUÍDA"]).astype(float)
ano = pd.to_datetime(df.ocorrencia_dia, dayfirst=True).dt.year
df["safra"] = ano - (ano - 2007) % 2  # biênios: 2007, 2009, ...
df["idade_aeronave"] = ano - df.aeronave_ano_fabricacao.where(df.aeronave_ano_fabricacao > 1930)
train_mask = df.safra <= 2021  # 2007-2022 treino, 2023-2026 OOT
print(f"linhas={len(df)} taxa alvo treino={df.y[train_mask].mean():.1%} OOT={df.y[~train_mask].mean():.1%}")

rows = []
for feat in ["aeronave_pmd", "idade_aeronave", "aeronave_assentos"]:
    d = df[[feat, "y", "safra"]].dropna()
    d = d[d[feat] > 0]
    tr, te = d[d.safra <= 2021], d[d.safra > 2021]
    x, y, s = tr[feat].to_numpy(float), tr.y.to_numpy(), tr.safra.to_numpy()
    trend = "descending" if np.corrcoef(x, y)[0, 1] < 0 else "ascending"
    safras = np.unique(s)

    ob_cuts = OptimalBinning(max_n_bins=6, min_bin_size=0.05).fit(x, y).splits
    methods = {
        "OptBinning padrão": ob_cuts,
        "OptBinning monotônico": OptimalBinning(max_n_bins=6, min_bin_size=0.05, monotonic_trend=trend).fit(x, y).splits,
        "SBOptimalBinning (3)": SBOptimalBinning(max_n_bins=6, min_bin_size=0.05, monotonic_trend=trend)
            .fit([x[s == t] for t in safras], [y[s == t] for t in safras]).splits,
        "Força bruta (4)": stable_binning(x, y, s, max_bins=6)[0],
        "Força bruta gap 2pp (4)": stable_binning(x, y, s, max_bins=6, min_gap=0.02)[0],
        "Busca local ±passo+split, rascunho=OptBinning (4b)": local_search_binning(x, y, s, ob_cuts)[0],
        "Busca local ±passo+split, rascunho=quintis (4b)": local_search_binning(x, y, s, np.quantile(x, [.2, .4, .6, .8]))[0],
    }
    for name, cuts in methods.items():
        cuts = np.asarray(cuts, float)
        r = {"variável": feat, "método": name, "bins": len(cuts) + 1}
        for tag, part in (("treino", tr), ("OOT", te)):
            _, n, bad = count_table(part[feat].to_numpy(float), part.y.to_numpy(), part.safra.to_numpy(), cuts)
            r[f"IV {tag}"] = round(iv(n.sum(0, keepdims=True), bad.sum(0, keepdims=True)), 3)
            r[f"cruz. {tag}"] = violations(n, bad)
            r[f"pares {tag}"] = n.shape[0] * (n.shape[1] - 1)
        r["cortes"] = np.round(cuts, 0).tolist()
        rows.append(r)

res = pd.DataFrame(rows)
pd.set_option("display.width", 250); pd.set_option("display.max_colwidth", 60)
print(res.to_string(index=False))
res.to_csv("resultados_cenipa.csv", index=False)
