"""Estudo piloto (8 participantes, 4 repetições cada): dados, figura única e cálculo amostral."""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

ARQ = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "static", "piloto_por_repeticao.csv")
# paleta categórica validada (8 cores, separação para daltonismo conferida)
CORES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
MARCAS = ["o", "s", "^", "D", "v", "p", "h", "8"]
TXT, TXT2, GRADE = "#1f1f1f", "#6b6b6b", "#e6e6e6"
MEDIDAS = {"flex": ("Pico de flexão do joelho", "flex_cinemetria", "flex_celular"),
           "valgo": ("Pico de valgo do joelho", "valgo_cinemetria", "valgo_celular")}


def carregar() -> pd.DataFrame:
    return pd.read_csv(ARQ)


def icc21(a, b) -> float:
    X = np.column_stack([a, b]); n, k = X.shape; gm = X.mean()
    msr = k * ((X.mean(1) - gm) ** 2).sum() / (n - 1); msc = n * ((X.mean(0) - gm) ** 2).sum() / (k - 1)
    mse = ((X - X.mean(1, keepdims=True) - X.mean(0, keepdims=True) + gm) ** 2).sum() / ((n - 1) * (k - 1))
    return float((msr - mse) / (msr + (k - 1) * mse + k * (msc - mse) / n))


def tabela(df: pd.DataFrame) -> pd.DataFrame:
    """Resumo por medida: 32 repetições e médias por participante."""
    linhas = []
    for _, (nome, k, c) in MEDIDAS.items():
        d = df[c] - df[k]; m = df.groupby("participante")[[k, c]].mean()
        linhas.append({"Medida": nome, "Cinemetria (média)": df[k].mean(), "Celular (média)": df[c].mean(),
                       "Diferença média": d.mean(), "Erro absoluto médio": d.abs().mean(),
                       "95% das diferenças (inferior)": d.mean() - 1.96 * d.std(ddof=1),
                       "95% das diferenças (superior)": d.mean() + 1.96 * d.std(ddof=1),
                       "r de Pearson": stats.pearsonr(df[k], df[c])[0],
                       "ICC (32 repetições)": icc21(df[k], df[c]), "ICC (médias por participante)": icc21(m[k], m[c])})
    return pd.DataFrame(linhas)


def figura(df: pd.DataFrame):
    parts = sorted(df.participante.unique())
    fig, axs = plt.subplots(2, 3, figsize=(15, 9))
    for lin, (chave, (nome, k, c)) in enumerate(MEDIDAS.items()):
        a1, a2, a3 = axs[lin]
        d = df[c] - df[k]; mu, sd = d.mean(), d.std(ddof=1)
        lo, hi = mu - 1.96 * sd, mu + 1.96 * sd
        for i, p in enumerate(parts):
            s = df[df.participante == p]; kw = dict(color=CORES[i], marker=MARCAS[i], s=46, edgecolor="white", linewidth=1.2, zorder=3)
            a1.scatter(s[k], s[c], label=p, **kw)
            a2.scatter((s[k] + s[c]) / 2, s[c] - s[k], **kw)
            dd = s[c] - s[k]
            a3.plot([i, i], [dd.min(), dd.max()], color=CORES[i], lw=2, solid_capstyle="round", zorder=2)
            a3.scatter([i], [dd.mean()], **kw)
        # A: correlação
        lim = [min(df[k].min(), df[c].min()) - 3, max(df[k].max(), df[c].max()) + 3]
        a1.plot(lim, lim, color=TXT2, lw=1, ls="--", zorder=1); a1.set_xlim(lim); a1.set_ylim(lim)
        r = stats.pearsonr(df[k], df[c])[0]; icc = icc21(df[k], df[c])
        mm = df.groupby("participante")[[k, c]].mean(); iccp = icc21(mm[k], mm[c])
        a1.text(0.04, 0.95, f"r = {r:.2f}\nICC = {icc:.2f} (32 repetições)\nICC = {iccp:.2f} (médias por participante)", transform=a1.transAxes, va="top", fontsize=10, color=TXT)
        a1.set_xlabel("cinemetria (°)"); a1.set_ylabel("celular (°)")
        # B: Bland-Altman
        for y, ls in [(mu, "-"), (lo, "--"), (hi, "--")]:
            a2.axhline(y, color=TXT2, lw=1, ls=ls, zorder=1)
        xr = a2.get_xlim()[1]
        a2.text(xr, mu, f" {mu:+.1f}°", va="center", fontsize=9, color=TXT)
        a2.text(xr, lo, f" {lo:+.1f}°", va="center", fontsize=9, color=TXT)
        a2.text(xr, hi, f" {hi:+.1f}°", va="center", fontsize=9, color=TXT)
        a2.set_xlabel("média dos dois métodos (°)"); a2.set_ylabel("celular − cinemetria (°)")
        # C: erro por participante
        a3.axhline(0, color=TXT2, lw=1, zorder=1)
        a3.set_xticks(range(len(parts))); a3.set_xticklabels(parts)
        a3.set_ylabel("celular − cinemetria (°)")
        for ax, let, tit in [(a1, "ABC"[0], "Correlação"), (a2, "ABC"[1], "Bland-Altman"), (a3, "ABC"[2], "Erro por participante (média e amplitude)")]:
            L = chr(ord(let) + 3 * lin)
            ax.set_title(f"{L}  {nome} — {tit}", loc="left", fontsize=11, color=TXT, fontweight="bold")
            ax.grid(color=GRADE, lw=0.8); ax.set_axisbelow(True)
            for sp in ("top", "right"):
                ax.spines[sp].set_visible(False)
            for sp in ("left", "bottom"):
                ax.spines[sp].set_color("#bdbdbd")
            ax.tick_params(colors=TXT2)
    h, l = axs[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=8, frameon=False, fontsize=10, bbox_to_anchor=(0.5, -0.01))
    fig.tight_layout(rect=(0, 0.04, 0.97, 1))
    return fig


# ───────────────────────────────── cálculo amostral (critério único: ICC do pico de valgo)
def n_walter(icc_esperado: float, icc_minimo: float, alfa: float = 0.05, poder: float = 0.80, k: int = 2) -> int:
    """Walter, Eliasziw & Donner (1998): H0 ICC ≤ icc_minimo × H1 ICC = icc_esperado, teste unilateral."""
    th = lambda r: r / (1 - r)
    c0 = (1 + k * th(icc_minimo)) / (1 + k * th(icc_esperado))
    z = stats.norm.ppf(1 - alfa) + stats.norm.ppf(poder)
    return int(np.ceil(1 + 2 * z ** 2 * k / (np.log(c0) ** 2 * (k - 1))))


def n_com_perdas(n: int, perdas: float) -> int:
    return int(np.ceil(n / (1 - perdas)))
