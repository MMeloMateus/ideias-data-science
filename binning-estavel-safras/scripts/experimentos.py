"""Comparação de métodos de binning estável em 3 bases públicas com safras.

- CENIPA (acidentes aéreos, Brasil): dano grave na aeronave; safras = biênios.
- Beijing PM2.5 (UCI): hora com PM2.5 > 75 µg/m³; safras = trimestres.
- Bike Sharing (UCI): hora com demanda acima da mediana do treino; safras = meses.
"""
import io, os, time, urllib.request, warnings, zipfile
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from optbinning import OptimalBinning
from pathlib import Path

from metricas import count_table, crossings, iv
from metodo_3_sboptimalbinning import sb_optbinning
from metodo_4_forca_bruta import forca_bruta
from metodo_4b_busca_local import busca_local

RAIZ = Path(__file__).resolve().parent.parent
DADOS, SAIDA = RAIZ / "dados", RAIZ / "resultados"



def fetch(url, path):
    if not os.path.exists(path):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        urllib.request.urlretrieve(url, path)
    return path


def uci(zip_url, member, folder=DADOS / "uci"):
    path = os.path.join(folder, member)
    if not os.path.exists(path):
        with zipfile.ZipFile(io.BytesIO(urllib.request.urlopen(zip_url).read())) as z:
            z.extract(member, folder)
    return path


def load_cenipa():
    base = "https://dedalo.sti.fab.mil.br/dadosabertos/"  # dados.gov.br, "CENIPA - Ocorrências Aeronáuticas"
    a = pd.read_csv(fetch(base + "aeronave.csv", DADOS / "cenipa" / "aeronave.csv"), sep=";", encoding="latin1")
    o = pd.read_csv(fetch(base + "ocorrencia.csv", DADOS / "cenipa" / "ocorrencia.csv"), sep=";", encoding="latin1")
    df = a.merge(o, left_on="codigo_ocorrencia2", right_on="codigo_ocorrencia")
    df = df[df.aeronave_nivel_dano != "***"]
    ano = pd.to_datetime(df.ocorrencia_dia, dayfirst=True).dt.year
    out = pd.DataFrame({
        "y": df.aeronave_nivel_dano.isin(["SUBSTANCIAL", "DESTRUÍDA"]).astype(float),
        "safra": ano - (ano - 2007) % 2,
        "peso_max_decolagem": df.aeronave_pmd.where(df.aeronave_pmd > 0),
        "idade_aeronave": ano - df.aeronave_ano_fabricacao.where(df.aeronave_ano_fabricacao > 1930),
        "assentos": df.aeronave_assentos.where(df.aeronave_assentos > 0),
        "hora_ocorrencia": pd.to_datetime(df.ocorrencia_hora, format="%H:%M:%S", errors="coerce").dt.hour,
        "latitude": pd.to_numeric(df.ocorrencia_latitude, errors="coerce"),
    })
    return out, out.safra <= 2021


def load_beijing():
    p = uci("https://archive.ics.uci.edu/static/public/381/beijing+pm2+5+data.zip",
            "PRSA_data_2010.1.1-2014.12.31.csv")
    df = pd.read_csv(p).dropna(subset=["pm2.5"])
    out = pd.DataFrame({
        "y": (df["pm2.5"] > 75).astype(float),
        "safra": df.year * 10 + (df.month - 1) // 3 + 1,  # 20101 = 2010T1
        "ponto_orvalho": df.DEWP, "temperatura": df.TEMP, "pressao": df.PRES,
        "vento_acumulado": df.Iws, "hora": df.hour,
    })
    return out, df.year <= 2013


def load_bike():
    p = uci("https://archive.ics.uci.edu/static/public/275/bike+sharing+dataset.zip", "hour.csv")
    df = pd.read_csv(p)
    train = df.dteday < "2012-07-01"
    out = pd.DataFrame({
        "y": (df.cnt > df.cnt[train].median()).astype(float),
        "safra": df.dteday.str[:7],
        "temperatura": df.temp, "sensacao_termica": df.atemp, "umidade": df.hum,
        "vento": df.windspeed, "hora": df.hr,
    })
    return out, train


def methods(x, y, s, trend):
    ob = lambda: OptimalBinning(max_n_bins=6, min_bin_size=0.05).fit(x, y).splits
    sb = lambda **kw: sb_optbinning(x, y, s, trend, **kw)
    m = {
        "OptBinning padrão": ob,
        "OptBinning monotônico": lambda: OptimalBinning(max_n_bins=6, min_bin_size=0.05, monotonic_trend=trend).fit(x, y).splits,
        "SBOptimalBinning (3)": sb,
        "SBOptimalBinning gap 2pp (3)": lambda: sb(min_gap=0.02),
        "Força bruta (4)": lambda: forca_bruta(x, y, s)[0],
        "Força bruta gap 2pp (4)": lambda: forca_bruta(x, y, s, min_gap=0.02)[0],
        "Busca local, rascunho quintis (4b)": lambda: busca_local(x, y, s, np.quantile(x, [.2, .4, .6, .8]))[0],
        "Busca local, rascunho OptBinning (4b)": lambda: busca_local(x, y, s, ob())[0],
        "Busca local, rascunho SB (3+4b)": lambda: busca_local(x, y, s, sb())[0],
    }
    return m


def evaluate(cuts, part, feat):
    _, n, bad = count_table(part[feat].to_numpy(float), part.y.to_numpy(), part.safra.to_numpy(), cuts)
    return (iv(n.sum(0), bad.sum(0)), *crossings(n, bad))


rows = []
for name, loader in [("CENIPA", load_cenipa), ("Beijing PM2.5", load_beijing), ("Bike Sharing", load_bike)]:
    df, train = loader()
    print(f"\n{name}: {len(df)} linhas, {df.safra[train].nunique()} safras treino, {df.safra[~train].nunique()} OOT, "
          f"taxa alvo treino {df.y[train].mean():.1%} / OOT {df.y[~train].mean():.1%}")
    for feat in [c for c in df.columns if c not in ("y", "safra")]:
        d = df[[feat, "y", "safra"]].dropna()
        tr, te = d[train.loc[d.index]], d[~train.loc[d.index]]
        x, y, s = tr[feat].to_numpy(float), tr.y.to_numpy(), tr.safra.to_numpy()
        trend = "descending" if np.corrcoef(x, y)[0, 1] < 0 else "ascending"
        for mname, fn in methods(x, y, s, trend).items():
            t0 = time.time()
            r = {"base": name, "variável": feat, "método": mname}
            try:
                cuts = np.asarray(fn(), float)
            except Exception as e:  # método sem solução viável para essa variável
                rows.append({**r, "erro": str(e)[:80]})
                continue
            r["bins"] = len(cuts) + 1
            r["IV treino"], r["cruz. treino"], r["pares treino"] = evaluate(cuts, tr, feat)
            r["IV OOT"], r["cruz. OOT"], r["pares OOT"] = evaluate(cuts, te, feat)
            r["segundos"] = round(time.time() - t0, 1)
            r["cortes"] = np.round(cuts, 3).tolist()
            rows.append(r)
        print(f"  {feat}: ok")

res = pd.DataFrame(rows)
SAIDA.mkdir(exist_ok=True)
res.to_csv(SAIDA / "resultados.csv", index=False)

# Placar: vencedor por variável = menor taxa de cruzamento OOT, depois maior IV OOT.
ok = res.dropna(subset=["IV OOT"]).copy()
ok["taxa cruz. OOT"] = ok["cruz. OOT"] / ok["pares OOT"]
best_iv = ok.groupby(["base", "variável"])["IV OOT"].transform("max")
ok["IV OOT / melhor"] = ok["IV OOT"] / best_iv
winners = (ok.sort_values(["taxa cruz. OOT", "IV OOT"], ascending=[True, False])
             .groupby(["base", "variável"]).head(1))
n_vars = res.groupby(["base", "variável"]).ngroups
placar = ok.groupby("método").agg(
    variaveis=("variável", "size"),
    zero_cruz_treino=("cruz. treino", lambda v: (v == 0).mean()),
    zero_cruz_OOT=("cruz. OOT", lambda v: (v == 0).mean()),
    taxa_cruz_OOT=("taxa cruz. OOT", "mean"),
    IV_OOT_vs_melhor=("IV OOT / melhor", "mean"),
    segundos_medio=("segundos", "mean"),
)
placar["vitorias"] = winners["método"].value_counts().reindex(placar.index).fillna(0).astype(int)
placar["falhas"] = n_vars - placar.variaveis
placar = placar.sort_values(["vitorias", "zero_cruz_OOT"], ascending=False)
placar.to_csv(SAIDA / "placar.csv")
pd.set_option("display.width", 250)
print("\n", placar.round(3).to_string())
print("\nVencedor por variável:\n", winners[["base", "variável", "método", "IV OOT", "cruz. OOT", "pares OOT"]].to_string(index=False))
