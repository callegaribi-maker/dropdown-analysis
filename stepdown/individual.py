"""
Análise individual do Lateral Step-Down Test (joelho + L5), sem dependência do Streamlit.

Dois modos:
  * "validação"  — com o arquivo do Kinem: o celular é comparado com a cinemetria
                   (mesmo método validado no estudo piloto com 8 participantes).
  * "só celular" — sem o Kinem (uso clínico): experimental, ainda não validado.

Entrada: uma pasta com os arquivos renomeados por `salvar_arquivos()`.
Saída: dicionário com qualidade da coleta, tabela por repetição, resumo e séries para os gráficos.
"""
from __future__ import annotations

import io
import os
import re
import tempfile

import numpy as np
import pandas as pd
from scipy.signal import find_peaks

from . import pipeline as pl

FS = pl.FS
NOME = "sessao"
FATOR_PADRAO = 0.894          # fator de escala único da flexão do celular (estudo piloto, 8 participantes)

# Faixas observadas no estudo piloto (8 adultos saudáveis) — contexto, não pontos de corte.
REFERENCIA_PILOTO = {
    "Pico de flexão do joelho (°)": "38 a 62",
    "Pico de valgo do joelho (°)": "−8 a +16",
    "Inclinação anterior do L5 (°)": "5 a 21",
    "Inclinação lateral do L5 (°)": "1 a 4",
    "Oscilação lateral do L5 (m/s²)": "0,2 a 0,4",
    "Descida do L5 — cinemetria (cm)": "7,6 a 13,5",
    "Deslocamento lateral do L5 — cinemetria (cm)": "−5,4 a +2,7",
}


# ───────────────────────────────────────────────────────────── arquivos
def papel_do_arquivo(nome_arquivo: str) -> str | None:
    """Identifica o papel do arquivo pelo nome: kinem, coxa_acc, coxa_gyr, perna_acc, perna_gyr, l5_acc, l5_gyr."""
    b = nome_arquivo.lower()
    if "kinem" in b:
        return "kinem"
    tipo = "acc" if ("acel" in b or "acc" in b) else ("gyr" if ("gyro" in b or "gir" in b) else None)
    if tipo is None:
        return None
    if re.search(r"(^|[_\-\s])l\s?5([_\-\s.]|$)", b) or "_l5" in b or "l5_" in b:
        return f"l5_{tipo}"
    if "coxa" in b or "quadril" in b:
        return f"coxa_{tipo}"
    if "perna" in b or "tornozelo" in b:
        return f"perna_{tipo}"
    return None


_DESTINO = {
    "kinem": f"Kinem_{NOME}_.txt",
    "coxa_acc": f"{NOME}_coxa_acelData.txt", "coxa_gyr": f"{NOME}_coxa_gyroData.txt",
    "perna_acc": f"{NOME}_perna_acelData.txt", "perna_gyr": f"{NOME}_perna_gyroData.txt",
    "l5_acc": f"{NOME}_l5_acelData.txt", "l5_gyr": f"{NOME}_l5_gyroData.txt",
}


def salvar_arquivos(conteudos: dict[str, bytes], pasta: str | None = None) -> str:
    """Grava os arquivos (papel → bytes) com os nomes padronizados numa pasta temporária."""
    pasta = pasta or tempfile.mkdtemp(prefix="stepdown_")
    for papel, dados in conteudos.items():
        if papel in _DESTINO and dados:
            with open(os.path.join(pasta, _DESTINO[papel]), "wb") as f:
                f.write(dados)
    return pasta


def _tem(pasta, papel):
    return os.path.exists(os.path.join(pasta, _DESTINO[papel]))


# ───────────────────────────────────────────────────────────── utilitários
def _zero_parado(t, sinal, t_inicio, ok=None):
    """Janela de 1 s mais parada (menor variação de `sinal`) nos 8 s antes de `t_inicio`."""
    melhor = None
    for a in np.arange(t_inicio - 8, t_inicio - 2.5, 0.1):
        w = (t > a) & (t < a + 1)
        if ok is not None:
            w &= ok
        if w.sum() < 50:
            continue
        sd = np.nanstd(sinal[w])
        if melhor is None or sd < melhor[0]:
            melhor = (sd, a)
    if melhor is None:
        return (t > t_inicio - 3.2) & (t < t_inicio - 2.2)
    return (t > melhor[1]) & (t < melhor[1] + 1)


def _rezero_por_descida(t, x, cyc):
    out = x.copy()
    for i, tc in enumerate(cyc):
        b = (t > tc - 2.5) & (t < tc - 1.8)
        seg = (t >= tc - 2.5) & (t < (cyc[i + 1] - 2.5 if i + 1 < len(cyc) else t[-1] + 1))
        out[seg] = x[seg] - np.nanmedian(x[b])
    return out


def _mais_consistentes(exc: pd.Series, n: int) -> list:
    """Índices das n repetições com excursão mais próxima da mediana (critério sem olhar o celular)."""
    dist = (exc - exc.median()).abs()
    return list(dist.sort_values(kind="stable").index[:n])


def _saltos_marcador(t, P, m):
    return int((np.linalg.norm(np.diff(P[m], axis=0), axis=1) > 0.02).sum())


# ───────────────────────────────────────────────────────────── L5
def _l5(pasta, t, ok_ref, cyc_todos, sel_t, coxa_files, lag_coxa, lag_esperado_base, orient_padrao, lado):
    """Inclinação anterior/lateral, rotação e oscilação do celular em L5, sincronizado pelo celular da coxa."""
    acc_f = os.path.join(pasta, _DESTINO["l5_acc"]); gyr_f = os.path.join(pasta, _DESTINO["l5_gyr"])
    tp, A, G = pl.load_phone(acc_f, gyr_f)
    tc_, Ac, Gc = pl.load_phone(*coxa_files)
    lags = []
    for ref, sig in [(np.linalg.norm(Ac, axis=1) - 9.81, np.linalg.norm(A, axis=1) - 9.81),
                     (np.degrees(np.linalg.norm(Gc, axis=1)), np.degrees(np.linalg.norm(G, axis=1)))]:
        r_ = np.interp(t + lag_coxa, tc_, ref, left=0, right=0)
        p_ = np.interp(t + lag_esperado_base, tp, sig, left=0, right=0)
        dl, cc = pl.xcorr_lag(r_, p_, max_lag_s=15.0)
        lags.append((lag_esperado_base + dl, cc))
    q = {"concordancia_s": abs(lags[0][0] - lags[1][0]), "corr": min(lags[0][1], lags[1][1])}
    if q["concordancia_s"] > 0.2:
        return None, q | {"motivo": f"acelerômetro e giroscópio do L5 discordam na sincronização ({lags[0][0]:.2f} × {lags[1][0]:.2f} s)"}
    lag = (lags[0][0] + lags[1][0]) / 2
    if (cyc_todos.max() + lag > tp[-1]) or (cyc_todos.min() - 8 + lag < tp[0]):
        return None, q | {"motivo": "o celular do L5 não cobre a fase de teste"}
    Ai = np.column_stack([np.interp(t + lag, tp, A[:, i], left=np.nan, right=np.nan) for i in range(3)])
    Gi = np.column_stack([np.interp(t + lag, tp, G[:, i], left=np.nan, right=np.nan) for i in range(3)])
    ok = ~np.isnan(Ai[:, 0]) & ok_ref
    Ai, Gi = np.nan_to_num(Ai), np.nan_to_num(Gi)
    Af = pl.lp(Ai, 1.0)
    w0 = _zero_parado(t, np.linalg.norm(Gi, axis=1), cyc_todos.min(), ok)
    gv = pl.unit(Af[w0].mean(0))
    rep = ok & (t > cyc_todos.min() - 2) & (t < cyc_todos.max() + 2)
    if orient_padrao:
        # celular nas costas, tela para fora e parte de cima para cima: eixo X do aparelho aponta para a DIREITA do participante
        xdir = np.array([1.0, 0, 0]); ml = pl.unit(xdir - (xdir @ gv) * gv); ap = np.cross(ml, gv)
        if lado == "esquerdo":
            ml = -ml   # + = para o lado da perna de apoio
    else:
        U = pl.unit(Af[rep]); D = U - gv; D = D - np.outer(D @ gv, gv)
        _, _, vt = np.linalg.svd(D - D.mean(0), full_matrices=False)
        ap = pl.unit(vt[0] - (vt[0] @ gv) * gv); ml = np.cross(gv, ap)

    def incl(eixo):
        return np.degrees(np.arcsin(np.clip(-(pl.unit(Af) @ eixo), -1, 1)))
    sag, fro = incl(ap), incl(ml)
    if orient_padrao:
        fro = -fro   # inclinação do tronco para +ml (lado de apoio) reduz a componente da gravidade em +ml
    if np.mean(sag[rep] - np.median(sag[w0])) < 0:
        sag = -sag
    sag = sag - np.median(sag[w0]); fro = fro - np.median(fro[w0])
    wz = np.degrees(Gi @ gv); acc_ml = Ai @ ml; acc_ml_lento = pl.lp(Ai, 0.5) @ ml
    linhas = []
    for tc in sel_t:
        w = (t > tc - 1.0) & (t < tc + 1.0); wb = (t > tc - 2.5) & (t < tc - 1.8); wd = (t > tc - 2.0) & (t < tc + 2.0)
        s_ = sag - np.median(sag[wb]); f_ = fro - np.median(fro[wb])
        rot = np.cumsum(np.where(wd, wz, 0)) / FS; rot = rot - rot[np.argmax(wd)]
        wo = (t > tc - 0.5) & (t < tc + 0.5)
        lat = f_[w][np.argmax(np.abs(f_[w]))]
        linhas.append(dict(t=tc, tronco_anterior=float(np.max(s_[w])),
                           tronco_lateral=float(lat if orient_padrao else abs(lat)),
                           rotacao_L5=float(np.max(np.abs(rot[wd]))),
                           oscilacao_lateral=float(np.std(acc_ml[wo] - acc_ml_lento[wo]))))
    return dict(t=t, sag=sag, fro=fro, ok=ok, linhas=pd.DataFrame(linhas), lag=lag), q


# ───────────────────────────────────────────────────────────── modo validação (com Kinem)
def _modo_validacao(pasta, n_rep, fator, orient_padrao, lado):
    o = pl.process(pasta, NOME)
    K, P, t, v = o["K"], o["P"], o["t"], o["valid"]
    c = o["ciclos"].copy()
    if len(c) < 2:
        raise ValueError("Foram detectadas menos de 2 repetições. Confira se a coleta tem o platô e as descidas.")
    kin, coxa, perna = pl.find_files(pasta, NOME)
    _, T, C, M, L = pl.load_kinem(kin)
    cyc = c.t.values
    # zero em pé (os dois métodos) + fator de escala na flexão
    w0 = _zero_parado(t, K["flex"], cyc.min())
    kf = K["flex"] - np.nanmedian(K["flex"][w0]); pf = P["flex"] - np.nanmedian(P["flex"][w0]); pfc = fator * pf
    kv, pv = _rezero_por_descida(t, K["frontal"], cyc), _rezero_por_descida(t, np.nan_to_num(P["frontal"]), cyc)
    ks, ps = _rezero_por_descida(t, K["shank_fr"], cyc), _rezero_por_descida(t, np.nan_to_num(P["shank_fr"]), cyc)
    linhas = []
    for _, r in c.iterrows():
        tc = r.t; w = (t > tc - .6) & (t < tc + .6); wb = (t > tc - 2.5) & (t < tc)
        am = lambda x: float(x[w][np.nanargmax(np.abs(x[w]))])
        linhas.append(dict(repeticao=int(r.ciclo), t=tc,
                           flex_kinem=float(np.nanmax(kf[w])), flex_cel=float(np.nanmax(pfc[w])),
                           exc_kinem=float(np.nanmax(kf[w]) - np.nanmin(kf[wb])), exc_cel=float(np.nanmax(pfc[w]) - np.nanmin(pfc[wb])),
                           valgo_kinem=am(kv), valgo_cel=am(pv), incl_perna_kinem=am(ks), incl_perna_cel=am(ps)))
    reps = pd.DataFrame(linhas)
    # marcador de L5 (cinemetria): deslocamento vertical (zero em pé) e lateral (+ = para o lado da perna de apoio)
    lat = (T - L).mean(0); lat[2] = 0; ml = lat / np.linalg.norm(lat)
    l5_vert = pl.lp_final(100 * (L[:, 2] - np.nanmedian(L[w0, 2])))
    l5_ml = pl.lp_final(100 * ((L - np.nanmedian(L[w0], axis=0)) @ ml))
    l5_ml_d = _rezero_por_descida(t, l5_ml, cyc)
    reps["l5_desce_cm"] = [float(-np.nanmin(l5_vert[(t > tc - .8) & (t < tc + .8)])) for tc in reps.t]
    reps["l5_lateral_cm"] = [float(l5_ml_d[(t > tc - 1.5) & (t < tc + .8)][np.nanargmax(np.abs(l5_ml_d[(t > tc - 1.5) & (t < tc + .8)]))]) for tc in reps.t]
    sel = _mais_consistentes(reps.exc_kinem, n_rep); reps["usada"] = reps.index.isin(sel)
    # qualidade
    m = (t > cyc.min() - 3) & (t < cyc.max() + 3)
    saltos = {"trocânter": _saltos_marcador(t, T, m), "côndilo": _saltos_marcador(t, C, m), "maléolo": _saltos_marcador(t, M, m)}
    qual = [
        ("Sincronização celular da coxa × cinemetria (r)", f"{o['lags']['coxa'][1]:.2f}", o["lags"]["coxa"][1] >= 0.5),
        ("Sincronização celular da perna × cinemetria (r)", f"{o['lags']['perna'][1]:.2f}", o["lags"]["perna"][1] >= 0.5),
        ("Arquivos de coxa e perna trocados", "sim — corrigido automaticamente" if o["trocado"] else "não", True),
        ("Saltos de marcador na fase de teste (> 2 cm em 10 ms)", ", ".join(f"{k}: {x}" for k, x in saltos.items()), sum(saltos.values()) == 0),
        ("Repetições detectadas / usadas", f"{len(reps)} / {int(reps.usada.sum())}", len(reps) >= n_rep),
    ]
    # L5
    l5 = None
    if _tem(pasta, "l5_acc") and _tem(pasta, "l5_gyr"):
        coxa_f = (perna, coxa) if o["trocado"] else (coxa, perna)
        l5, q5 = _l5(pasta, t, v, cyc, reps[reps.usada].t.values, coxa_f[0], o["lags"]["coxa"][0],
                     o["lags"]["coxa"][0], orient_padrao, lado)
        if l5 is None:
            qual.append(("Celular do L5", q5["motivo"], False))
        else:
            qual.append(("Sincronização do L5 (acelerômetro × giroscópio)", f"diferença {q5['concordancia_s']:.2f} s, r = {q5['corr']:.2f}", True))
            reps = reps.merge(l5["linhas"], on="t", how="left")
    # sinais para conferir a sincronização: velocidade angular do segmento (cinemetria) × celular alinhado
    coxa_f = (perna, coxa) if o["trocado"] else (coxa, perna)
    sinc = {}
    for seg, files, wref in [("Coxa", coxa_f[0], K["w_th"]), ("Perna", coxa_f[1], K["w_sh"])]:
        tp_, _, G_ = pl.load_phone(*files); lag_ = o["lags"][seg.lower()][0]
        Gi_ = np.column_stack([np.interp(t + lag_, tp_, G_[:, i], left=np.nan, right=np.nan) for i in range(3)])
        sinc[seg] = dict(ref=pl.lp(np.nan_to_num(wref), 3), cel=pl.lp(np.nan_to_num(np.degrees(np.linalg.norm(Gi_, axis=1))), 3),
                         ref_nome="cinemetria (velocidade angular do segmento)", atraso=lag_)
    serie = dict(t=t, valid=v, flex_kinem_bruto=K["flex"], flex_cel_bruto=P["flex"], flex_kinem=kf, flex_cel=pfc,
                 valgo_kinem=kv, valgo_cel=pv, incl_kinem=ks, incl_cel=ps, plat=K["plat"], sinc=sinc,
                 l5_vert=l5_vert, l5_ml=l5_ml, l5_ml_d=l5_ml_d)
    return reps, qual, serie, l5


# ───────────────────────────────────────────────────────────── modo só celular (sem Kinem) — experimental
def _modo_so_celular(pasta, n_rep, fator, orient_padrao, lado):
    coxa_f = (os.path.join(pasta, _DESTINO["coxa_acc"]), os.path.join(pasta, _DESTINO["coxa_gyr"]))
    perna_f = (os.path.join(pasta, _DESTINO["perna_acc"]), os.path.join(pasta, _DESTINO["perna_gyr"]))
    t1, A1, G1 = pl.load_phone(*coxa_f); t2, A2, G2 = pl.load_phone(*perna_f)
    # sincroniza a perna na coxa (acelerômetro e giroscópio)
    lags = []
    for ref, sig in [(np.linalg.norm(A1, axis=1), np.linalg.norm(A2, axis=1)), (np.linalg.norm(G1, axis=1), np.linalg.norm(G2, axis=1))]:
        lags.append(pl.xcorr_lag(ref, np.interp(t1, t2, sig, left=0, right=0), max_lag_s=15))
    lag = (lags[0][0] + lags[1][0]) / 2
    t = t1
    A2i = np.column_stack([np.interp(t + lag, t2, A2[:, i], left=np.nan, right=np.nan) for i in range(3)])
    G2i = np.column_stack([np.interp(t + lag, t2, G2[:, i], left=np.nan, right=np.nan) for i in range(3)])
    v = ~np.isnan(A2i[:, 0]); A2i, G2i = np.nan_to_num(A2i), np.nan_to_num(G2i)
    quiet = np.zeros(len(t), bool); iv = np.where(v)[0]; quiet[iv[0]:iv[0] + int(2 * FS)] = True
    act = v & (np.degrees(np.linalg.norm(G2i, axis=1)) > 20)
    a1, a2 = pl.ml_axis(G1, act), pl.ml_axis(G2i, act)

    def joelho(a1, a2):
        k = pl.segment_tilt(A1, G1, quiet, a1) - pl.segment_tilt(A2i, G2i, quiet, a2)
        return k if np.percentile(k[v], 95) > -np.percentile(k[v], 5) else -k
    k0 = joelho(a1, a2)
    plat = pl.find_plateau(t, pl.lp(np.abs(k0)), thr=60)
    rep_mask = v & (t > (plat[1] + 5 if plat else 5))
    if np.corrcoef(G1[rep_mask] @ a1, G2i[rep_mask] @ a2)[0, 1] > 0:   # coxa e perna giram em sentidos opostos no agachamento
        a1 = -a1
    knee = pl.lp_final(joelho(a1, a2)); knee[~v] = np.nan
    plat = pl.find_plateau(t, knee, thr=60)
    t_ini = plat[1] + 5 if plat else 5
    pk, _ = find_peaks(np.where((t > t_ini) & v, np.nan_to_num(knee), -999), prominence=15, distance=int(1.5 * FS))
    if len(pk) < 2:
        raise ValueError("Foram detectadas menos de 2 repetições pelos celulares.")
    cyc_all = t[pk]
    w0 = _zero_parado(t, knee, cyc_all.min(), v)
    kz = fator * (knee - np.nanmedian(knee[w0]))
    linhas = []
    for i, p in enumerate(pk):
        w = (t > t[p] - .6) & (t < t[p] + .6); wb = (t > t[p] - 2.5) & (t < t[p])
        linhas.append(dict(repeticao=i + 1, t=t[p], flex_cel=float(np.nanmax(kz[w])), exc_cel=float(np.nanmax(kz[w]) - np.nanmin(kz[wb]))))
    reps = pd.DataFrame(linhas)
    reps = reps[reps.exc_cel > 20].reset_index(drop=True)
    # descarta picos fora do padrão (ex.: descer do degrau ao final) e picos isolados no início ou no fim
    med = reps.flex_cel.median()
    reps = reps[(reps.flex_cel < med + 15) & (reps.flex_cel > med - 25)].reset_index(drop=True)
    for _ in range(2):
        if len(reps) > 3:
            gaps = np.diff(reps.t.values); g_med = np.median(gaps)
            if gaps[0] > 1.8 * g_med:
                reps = reps.iloc[1:].reset_index(drop=True)
            elif gaps[-1] > 1.8 * g_med:
                reps = reps.iloc[:-1].reset_index(drop=True)
    reps["repeticao"] = np.arange(1, len(reps) + 1)
    if len(reps) < 3 or not (20 <= reps.flex_cel.median() <= 90):
        raise ValueError("No modo só celular, o resultado ficou fisiologicamente implausível "
                         f"({len(reps)} repetições, pico mediano de {reps.flex_cel.median():.0f}°). "
                         "Provável causa: orientação dos aparelhos diferente da esperada ou arquivos de coxa e perna trocados. "
                         "Envie também o arquivo do Kinem para usar o modo validação.")
    sel = _mais_consistentes(reps.exc_cel, n_rep); reps["usada"] = reps.index.isin(sel)
    qual = [("Sincronização perna × coxa (acelerômetro e giroscópio)", f"diferença {abs(lags[0][0] - lags[1][0]):.2f} s", abs(lags[0][0] - lags[1][0]) < 0.2),
            ("Repetições detectadas / usadas", f"{len(reps)} / {int(reps.usada.sum())}", len(reps) >= n_rep),
            ("Modo", "só celular — experimental, ainda não validado contra a cinemetria", False)]
    l5 = None
    if _tem(pasta, "l5_acc") and _tem(pasta, "l5_gyr"):
        l5, q5 = _l5(pasta, t, v, reps.t.values, reps[reps.usada].t.values, coxa_f, 0.0, 0.0, orient_padrao, lado)
        if l5 is None:
            qual.append(("Celular do L5", q5["motivo"], False))
        else:
            qual.append(("Sincronização do L5 (acelerômetro × giroscópio)", f"diferença {q5['concordancia_s']:.2f} s", True))
            reps = reps.merge(l5["linhas"], on="t", how="left")
    sinc = {"Perna × coxa": dict(ref=pl.lp(np.degrees(np.linalg.norm(G1, axis=1)), 3),
                                 cel=pl.lp(np.degrees(np.linalg.norm(G2i, axis=1)), 3),
                                 ref_nome="celular da coxa (velocidade angular)", atraso=lag)}
    serie = dict(t=t, valid=v, flex_cel_bruto=knee, flex_cel=kz, plat=plat, sinc=sinc)
    return reps, qual, serie, l5


# ───────────────────────────────────────────────────────────── entrada principal
def analisar(pasta: str, n_rep: int = 4, fator: float = FATOR_PADRAO, l5_orientacao_padrao: bool = False,
             lado: str = "direito") -> dict:
    for p in ("coxa_acc", "coxa_gyr", "perna_acc", "perna_gyr"):
        if not _tem(pasta, p):
            raise ValueError("Faltam arquivos dos celulares da coxa e da perna (acelerômetro e giroscópio).")
    modo = "validação" if _tem(pasta, "kinem") else "só celular"
    if modo == "validação":
        reps, qual, serie, l5 = _modo_validacao(pasta, n_rep, fator, l5_orientacao_padrao, lado)
    else:
        reps, qual, serie, l5 = _modo_so_celular(pasta, n_rep, fator, l5_orientacao_padrao, lado)
    u = reps[reps.usada]
    nomes = [("flex_cel", "Pico de flexão do joelho (°)"), ("exc_cel", "Excursão de flexão (°)"),
             ("valgo_cel", "Pico de valgo do joelho (°)"), ("tronco_anterior", "Inclinação anterior do L5 (°)"),
             ("tronco_lateral", "Inclinação lateral do L5 (°)"), ("rotacao_L5", "Rotação do L5 (°)"),
             ("oscilacao_lateral", "Oscilação lateral do L5 (m/s²)"),
             ("l5_desce_cm", "Descida do L5 — cinemetria (cm)"), ("l5_lateral_cm", "Deslocamento lateral do L5 — cinemetria (cm)")]
    resumo = []
    for col, nome in nomes:
        if col in u and u[col].notna().any():
            linha = {"Medida": nome, "Celular — média": u[col].mean(), "Celular — DP": u[col].std(ddof=1)}
            kcol = col.replace("_cel", "_kinem")
            if col.endswith("_cel") and kcol in u:
                linha["Cinemetria — média"] = u[kcol].mean()
                linha["Diferença média (celular − cinemetria)"] = (u[col] - u[kcol]).mean()
            linha["Faixa no estudo piloto"] = REFERENCIA_PILOTO.get(nome, "")
            resumo.append(linha)
    res = dict(modo=modo, repeticoes=reps, qualidade=qual, resumo=pd.DataFrame(resumo), serie=serie, l5=l5,
               parametros=dict(n_rep=n_rep, fator=fator, l5_orientacao_padrao=l5_orientacao_padrao, lado=lado))
    res["fases"], res["fases_resumo"] = fases(res)
    return res


# ───────────────────────────────────────────────────────────── fases: preparo, descida, subida
LIMIAR_FASE = 0.10   # início da descida / fim da subida = 10% da excursão acima do vale


def _limites_fase(t, s, tp, t_prev, t_next):
    """Início da descida, pico e fim da subida de uma repetição, pela curva de flexão `s`."""
    lim_a = max(tp - 3.5, (t_prev + tp) / 2 if t_prev is not None else tp - 3.5)
    lim_b = min(tp + 3.5, (tp + t_next) / 2 if t_next is not None else tp + 3.5)
    wa = (t >= lim_a) & (t <= tp); wb = (t >= tp) & (t <= lim_b)
    ip = np.where(t >= tp)[0][0]
    ia = np.where(wa)[0][np.nanargmin(s[wa])]; ib = np.where(wb)[0][np.nanargmin(s[wb])]
    thr_a = s[ia] + LIMIAR_FASE * (s[ip] - s[ia]); thr_b = s[ib] + LIMIAR_FASE * (s[ip] - s[ib])
    seg_a = np.where((np.arange(len(t)) >= ia) & (np.arange(len(t)) <= ip) & (s <= thr_a))[0]
    seg_b = np.where((np.arange(len(t)) >= ip) & (np.arange(len(t)) <= ib) & (s <= thr_b))[0]
    i_ini = seg_a[-1] if len(seg_a) else ia
    i_fim = seg_b[0] if len(seg_b) else ib
    return i_ini, ip, i_fim


def fases(res: dict):
    """Divide cada repetição usada em preparo (parado antes da descida), descida e subida."""
    s_, reps, l5 = res["serie"], res["repeticoes"], res["l5"]
    t = s_["t"]; tem_k = "flex_kinem" in s_
    sref = s_["flex_kinem"] if tem_k else s_["flex_cel"]      # tempos das fases pela referência disponível
    scel = s_["flex_cel"]
    todas = reps.t.values
    linhas = []
    fim_anterior = None
    for i, r in reps.iterrows():
        t_prev = todas[i - 1] if i > 0 else None; t_next = todas[i + 1] if i + 1 < len(todas) else None
        i_ini, ip, i_fim = _limites_fase(t, sref, r.t, t_prev, t_next)
        if not r.usada:
            fim_anterior = t[i_fim]; continue
        t_ini, t_pk, t_fim = t[i_ini], t[ip], t[i_fim]
        # preparo: trecho contínuo, antes do início, com a flexão abaixo do limiar (no máximo 3 s)
        j = i_ini
        while j > 0 and t[j - 1] >= t_ini - 3.0 and sref[j - 1] <= sref[i_ini] + 0.5:
            j -= 1
        t_prep = max(t[j], fim_anterior if fim_anterior is not None else t[j])
        cel_ini, cel_pk, cel_fim = _limites_fase(t, scel, r.t, t_prev, t_next)
        janelas = {"Preparo": (t_prep, t_ini), "Descida": (t_ini, t_pk), "Subida": (t_pk, t_fim)}
        for fase, (a, b) in janelas.items():
            w = (t >= a) & (t <= b)
            if w.sum() < 3:
                continue
            lin = dict(repeticao=int(r.repeticao), fase=fase, inicio_s=a, fim_s=b, duracao_s=b - a)
            fl = scel[w]
            if fase != "Preparo":
                lin["amplitude_flexao_cel"] = float(abs(fl[-1] - fl[0]))
                vel = np.gradient(scel, 1 / FS)[w]
                lin["velocidade_media_cel"] = float(lin["amplitude_flexao_cel"] / max(b - a, 1e-6))
                lin["velocidade_pico_cel"] = float(np.nanmax(np.abs(vel)))
                if tem_k:
                    flk = s_["flex_kinem"][w]
                    lin["amplitude_flexao_kinem"] = float(abs(flk[-1] - flk[0]))
                    lin["duracao_celular_s"] = float((t[cel_pk] - t[cel_ini]) if fase == "Descida" else (t[cel_fim] - t[cel_pk]))
            else:
                lin["flexao_media_cel"] = float(np.nanmean(fl))
            if "valgo_cel" in s_:
                vc = s_["valgo_cel"][w]; lin["valgo_pico_cel"] = float(vc[np.nanargmax(np.abs(vc))])
                vk = s_["valgo_kinem"][w]; lin["valgo_pico_kinem"] = float(vk[np.nanargmax(np.abs(vk))])
            if "l5_vert" in s_:
                lv = s_["l5_vert"][w]; lin["l5_vertical_cm"] = float(lv[-1] - lv[0]) if fase != "Preparo" else float(np.nanmax(lv) - np.nanmin(lv))
                lm = s_["l5_ml_d"][w]; lin["l5_lateral_cm"] = float(lm[np.nanargmax(np.abs(lm))])
            if l5 is not None and l5["ok"][w].any():
                wl = w & l5["ok"]
                sag = l5["sag"][wl]; fro = l5["fro"][wl]
                lin["tronco_anterior_max"] = float(np.nanmax(sag) - np.nanmin(sag)) if fase == "Preparo" else float(np.nanmax(sag))
                lin["tronco_lateral_max"] = float(np.nanmax(np.abs(fro - np.nanmedian(fro))))
            linhas.append(lin)
        fim_anterior = t_fim
    df = pd.DataFrame(linhas)
    if df.empty:
        return df, df
    num = [c for c in df.columns if c not in ("repeticao", "fase", "inicio_s", "fim_s")]
    resumo = df.groupby("fase", sort=False)[num].agg(["mean", "std"])
    resumo.columns = [f"{a} ({'média' if b == 'mean' else 'DP'})" for a, b in resumo.columns]
    return df, resumo.reset_index()


# ───────────────────────────────────────────────────────────── dados brutos (para visualização)
def brutos(pasta: str) -> dict:
    """Sinais brutos de cada arquivo, sem sincronização nem filtro."""
    out = {}
    if _tem(pasta, "kinem"):
        kin, _, _ = pl.find_files(pasta, NOME)
        t, T, C, M, L = pl.load_kinem(kin)
        out["Kinem — posição vertical dos marcadores (m)"] = dict(t=t, series={"L5": L[:, 2], "Trocânter": T[:, 2], "Côndilo": C[:, 2], "Maléolo": M[:, 2]})
    for seg, rot in [("coxa", "Coxa"), ("perna", "Perna"), ("l5", "L5")]:
        if _tem(pasta, f"{seg}_acc") and _tem(pasta, f"{seg}_gyr"):
            tp, A, G = pl.load_phone(os.path.join(pasta, _DESTINO[f"{seg}_acc"]), os.path.join(pasta, _DESTINO[f"{seg}_gyr"]))
            out[f"{rot} — acelerômetro (m/s²)"] = dict(t=tp, series={e: A[:, i] for i, e in enumerate("XYZ")})
            out[f"{rot} — giroscópio (rad/s)"] = dict(t=tp, series={e: G[:, i] for i, e in enumerate("XYZ")})
    return out


# ───────────────────────────────────────────────────────────── saídas
def figura(res: dict):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    KC, CC = "#1f4e79", "#e07b00"
    s, reps, l5 = res["serie"], res["repeticoes"], res["l5"]
    t = s["t"]; cyc = reps.t.values; t0, t1 = cyc.min() - 3, cyc.max() + 3; m = (t > t0) & (t < t1) & s["valid"]
    linhas = [("flex", "Flexão do joelho (°) — zero em pé, com fator de escala")]
    if "valgo_cel" in s:
        linhas.append(("valgo", "Valgo (+) / varo (−) do joelho (°) — zerado antes de cada descida"))
    if l5 is not None:
        linhas += [("l5sag", "Inclinação anterior do L5 (°)"), ("l5fro", "Inclinação lateral do L5 (°)")]
    fig, axs = plt.subplots(len(linhas) + 1, 1, figsize=(12, 2.6 * (len(linhas) + 1)))
    ax = axs[0]
    if "flex_kinem_bruto" in s:
        ax.plot(t, s["flex_kinem_bruto"], color=KC, lw=1.6, label="cinemetria")
    ax.plot(t, np.where(s["valid"], s["flex_cel_bruto"], np.nan), color=CC, lw=1.6, label="celulares")
    if s.get("plat"):
        ax.axvspan(*s["plat"], color="#eee", zorder=0)
    ax.axvspan(t0, t1, color="#e8f0f8", zorder=0)
    ax.set_title("Coleta completa — flexão do joelho (sem correção); cinza = platô, azul = fase de teste", fontsize=10, loc="left")
    ax.legend(frameon=False, fontsize=8, loc="upper right")
    for ax, (k, titulo) in zip(axs[1:], linhas):
        if k == "flex":
            if "flex_kinem" in s:
                ax.plot(t[m] - t0, s["flex_kinem"][m], color=KC, lw=1.8)
            ax.plot(t[m] - t0, s["flex_cel"][m], color=CC, lw=1.8)
        elif k == "valgo":
            ax.plot(t[m] - t0, s["valgo_kinem"][m], color=KC, lw=1.8); ax.plot(t[m] - t0, s["valgo_cel"][m], color=CC, lw=1.8)
            ax.axhline(0, color="#999", lw=.8)
        else:
            ml_ = m & l5["ok"]
            ax.plot(t[ml_] - t0, (l5["sag"] if k == "l5sag" else l5["fro"])[ml_], color="#555", lw=1.8); ax.axhline(0, color="#999", lw=.8)
        for _, r in reps.iterrows():
            if r.usada:
                ax.axvline(r.t - t0, color="#999", lw=.6, ls=":")
            else:
                ax.axvspan(r.t - t0 - 1.6, r.t - t0 + 1.6, color="#eee", zorder=0)
        ax.set_title(titulo, fontsize=10, loc="left"); ax.grid(alpha=.2)
    axs[-1].set_xlabel("tempo desde o início da fase de teste (s); pontilhado = repetições usadas; cinza = não usadas")
    for a in axs:
        a.spines["top"].set_visible(False); a.spines["right"].set_visible(False)
    fig.tight_layout()
    return fig


def excel(res: dict) -> bytes:
    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as w:
        res["resumo"].round(2).to_excel(w, sheet_name="Resumo", index=False)
        res["repeticoes"].round(2).to_excel(w, sheet_name="Por_repeticao", index=False)
        pd.DataFrame(res["qualidade"], columns=["Item", "Valor", "OK"]).to_excel(w, sheet_name="Qualidade", index=False)
        if res.get("fases") is not None and not res["fases"].empty:
            res["fases"].round(2).to_excel(w, sheet_name="Fases", index=False)
            res["fases_resumo"].round(2).to_excel(w, sheet_name="Fases_resumo", index=False)
        pd.DataFrame([res["parametros"] | {"modo": res["modo"]}]).to_excel(w, sheet_name="Parametros", index=False)
    return buf.getvalue()
