"""Método 3: SBOptimalBinning do OptBinning (otimização estocástica por cenários).

Cada safra vira um cenário; busca um único conjunto de cortes que maximiza o IV esperado,
impondo a tendência monotônica. Não funciona para relação em U (quebra com erro interno).
"""
import numpy as np
from optbinning.binning.uncertainty import SBOptimalBinning


def sb_optbinning(x, y, safra, trend, max_bins=6, min_bin_pct=0.05, min_gap=0.0):
    safras = np.unique(safra)
    sb = SBOptimalBinning(max_n_bins=max_bins, min_bin_size=min_bin_pct,
                          monotonic_trend=trend, min_event_rate_diff=min_gap)
    sb.fit([x[safra == t] for t in safras], [y[safra == t] for t in safras])
    return sb.splits
