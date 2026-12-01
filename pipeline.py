"""
Pipeline step-down: Kinem (3 marcadores do membro) x 2 celulares (coxa e perna).

Para cada participante:
  1. Kinem: ângulo 3D do joelho (flexão, independe da orientação do sujeito) e
     ângulo frontal projetado nos eixos do PRÓPRIO sujeito (AP estimado pelo platô).
  2. Celulares: reamostra a 100 Hz, sincroniza cada celular com o Kinem por
     correlação cruzada da velocidade angular do segmento, estima o eixo de
     flexão (ML) pela PCA do giroscópio, e calcula a inclinação de cada segmento
     por filtro complementar (giroscópio + acelerômetro). Joelho = perna - coxa.
     Sem ganho de calibração (ganho 1): o celular é medido "cru" contra o Kinem.
  3. Detecta o platô (flexão sustentada) e os ciclos de teste no Kinem e extrai
     pico de flexão e pico de valgo por ciclo, nos dois métodos.
"""
import glob, re, sys
import numpy as np, pandas as pd
from scipy.signal import find_peaks, butter, filtfilt

FS = 100.0
FC_FINAL = 1.0   # passa-baixa final (Hz), igual nos dois métodos: o step-down fica bem abaixo de 1 Hz


def lp_final(x):
    """Butterworth 4ª ordem, sem atraso; preserva trechos sem dado (NaN)."""
    nan = np.isnan(x)
    b, a = butter(4, FC_FINAL / (FS / 2))
    y = filtfilt(b, a, np.nan_to_num(x))
    y[nan] = np.nan
    return y


def lp(x, fc=6.0, fs=FS):
    b, a = butter(2, fc / (fs / 2))
    return filtfilt(b, a, x, axis=0)


# ---------------------------------------------------------------- Kinem
def load_kinem(path):
    k = pd.read_csv(path, sep="\t", encoding="latin1")
    if not pd.api.types.is_numeric_dtype(k.iloc[:, 0]) and k.iloc[:, 0].astype(str).str.contains(",").any():
        k = pd.read_csv(path, sep="\t", encoding="latin1", decimal=",")   # exportação com vírgula decimal
    cols = list(k.columns)

    def mk(*keys):
        base = [c for c in cols if any(k in c for k in keys) and c.endswith(" X")][0][:-2]
        P = k[[base + " X", base + " Y", base + " Z"]].apply(pd.to_numeric, errors="coerce")
        P = P.interpolate(limit_direction="both").values
        return P

    t = k.iloc[:, 0].values.astype(float)
    T, C, M, L = mk("Troc"), mk("ndilo"), mk("olo lateral", "Osso externo do torn"), mk("L 5")
    # reamostra para grade regular de 100 Hz
    tg = np.arange(t[0], t[-1], 1 / FS)
    f = lambda P: np.column_stack([np.interp(tg, t, P[:, i]) for i in range(3)])
    return tg - tg[0], f(T), f(C), f(M), f(L)


def unit(v):
    return v / np.linalg.norm(v, axis=-1, keepdims=True)


def kinem_angles(t, T, C, M, L):
    th, sh = unit(C - T), unit(M - C)
    flex3d = np.degrees(np.arccos(np.clip(np.sum(th * sh, 1), -1, 1)))
    flex3d_f = lp(flex3d)
    # platô: maior trecho contínuo com flexão > 70°
    plat = find_plateau(t, flex3d_f)
    z = np.array([0, 0, 1.0])
    st = (t > 0.5) & (t < 2.5)
    # eixo AP: direção principal do deslocamento horizontal do joelho em relação ao
    # tornozelo durante a fase de teste (o joelho vai para a frente ao descer)
    t_cyc = plat[1] + 3 if plat is not None else 5
    cyc = (t > t_cyc) & (flex3d_f > 15)
    if cyc.sum() < 100:
        cyc = flex3d_f > 15
    H = (C - M)[cyc][:, :2]
    u_, s_, vt = np.linalg.svd(H - H.mean(0), full_matrices=False)
    ap = np.r_[vt[0], 0.0]
    # eixo lateral: do L5 (linha média) para o trocânter, componente horizontal ⟂ AP
    lat = (T - L).mean(0); lat[2] = 0; lat -= (lat @ ap) * ap
    ml = lat / np.linalg.norm(lat)
    ap = np.cross(ml, z)  # base ortonormal consistente
    # valgo no plano frontal: desvio do joelho em relação à linha trocânter–maléolo
    pf = lambda P: np.column_stack([P @ ml, P @ z])
    T2, C2, M2 = pf(T), pf(C), pf(M)
    v1, v2 = T2 - C2, M2 - C2
    inc = np.degrees(np.arccos(np.clip(np.sum(v1 * v2, 1) / np.linalg.norm(v1, axis=1) / np.linalg.norm(v2, axis=1), -1, 1)))
    # lado: joelho medial à linha T-M -> valgo positivo (ml aponta para lateral)
    tm = M2 - T2; tc = C2 - T2
    cross = tm[:, 0] * tc[:, 1] - tm[:, 1] * tc[:, 0]
    x_line = T2[:, 0] + tm[:, 0] * (tc[:, 1] / np.where(tm[:, 1] == 0, 1e-9, tm[:, 1]))
    medial = C2[:, 0] < x_line
    frontal = np.where(medial, 1, -1) * (180 - inc)
    # referência: em pé, logo antes da fase de teste
    pre = (t > t_cyc - 2) & (t < t_cyc + 1) & (flex3d_f < np.percentile(flex3d_f[t > t_cyc], 20) + 5)
    if pre.sum() < 20:
        pre = st
    frontal_abs = frontal.copy()
    sk = C - M  # tornozelo -> joelho
    shank_fr = -np.degrees(np.arctan2(sk @ ml, sk @ z))   # joelho medial ao tornozelo = +
    shank_fr = shank_fr - np.median(shank_fr[pre])
    frontal = frontal - np.median(frontal[pre])
    # segmento: velocidade angular (magnitude) para sincronização
    w_th = np.degrees(np.linalg.norm(np.gradient(lp(th), 1 / FS, axis=0), axis=1))
    w_sh = np.degrees(np.linalg.norm(np.gradient(lp(sh), 1 / FS, axis=0), axis=1))
    tilt = lambda v: np.degrees(np.arctan2(v @ ap, -(v @ z)))
    return dict(flex=flex3d_f, frontal=lp(frontal), frontal_abs=lp(frontal_abs), shank_fr=lp(shank_fr), pre=pre, plat=plat, w_th=w_th, w_sh=w_sh,
                tilt_th=lp(tilt(th)), tilt_sh=lp(tilt(sh)),
                thigh_len=np.linalg.norm(C - T, axis=1))


def find_plateau(t, flex, thr=70, min_dur=3):
    above = flex > thr
    best = None
    i = 0
    while i < len(above):
        if above[i]:
            j = i
            while j < len(above) and above[j]:
                j += 1
            if (t[j - 1] - t[i]) >= min_dur and (best is None or t[j - 1] - t[i] > best[1] - best[0]):
                best = (t[i], t[j - 1])
            i = j
        else:
            i += 1
    return best


# ---------------------------------------------------------------- celular
def load_phone(acc_path, gyr_path):
    a = pd.read_csv(acc_path); g = pd.read_csv(gyr_path)
    t0 = max(a.TempoMs.iloc[0], g.TempoMs.iloc[0]) / 1000
    t1 = min(a.TempoMs.iloc[-1], g.TempoMs.iloc[-1]) / 1000
    tg = np.arange(t0, t1, 1 / FS)
    A = np.column_stack([np.interp(tg, a.TempoMs / 1000, a[c]) for c in "XYZ"])
    G = np.column_stack([np.interp(tg, g.TempoMs / 1000, g[c]) for c in "XYZ"])
    return tg - tg[0], lp(A, 10), lp(G, 10)


def _robusto(x):
    """atenua picos isolados (artefato de rastreamento) antes da correlação."""
    from scipy.signal import medfilt
    x = medfilt(np.nan_to_num(x), 11)
    return np.minimum(x, np.percentile(x, 98))


def xcorr_lag(ref, sig, max_lag_s=40):
    """lag (s) tal que sig(t + lag) ~ ref(t)."""
    ref, sig = _robusto(ref), _robusto(sig)
    r = (ref - ref.mean()) / (ref.std() + 1e-9)
    s = (sig - sig.mean()) / (sig.std() + 1e-9)
    n = len(r) + len(s)
    nfft = 1 << (n - 1).bit_length()
    cc = np.fft.irfft(np.fft.rfft(s, nfft) * np.conj(np.fft.rfft(r, nfft)), nfft)
    L = int(max_lag_s * FS)
    lags = np.r_[np.arange(0, L), np.arange(-L, 0)]
    vals = np.r_[cc[:L], cc[-L:]]
    i = np.argmax(vals)
    return lags[i] / FS, vals[i] / min(len(r), len(s))


def segment_tilt(A, G, quiet, axis, alpha=0.98):
    """Inclinação do segmento em torno de `axis` (frame do celular), em graus.
    Filtro complementar: giroscópio integrado + inclinação pelo acelerômetro."""
    g0 = A[quiet].mean(0)
    axis = unit(axis)

    def perp(v):
        return v - np.outer(v @ axis, axis) if v.ndim == 2 else v - (v @ axis) * axis

    p0 = unit(perp(g0)); q0 = np.cross(axis, p0)
    P = perp(A)
    acc_ang = -np.degrees(np.arctan2(P @ q0, P @ p0))  # mesmo sentido da rotação do giroscópio
    gb = G[quiet].mean(0)
    w = np.degrees((G - gb) @ axis)
    ang = np.zeros(len(w)); dt = 1 / FS
    for i in range(1, len(w)):
        ang[i] = alpha * (ang[i - 1] + w[i] * dt) + (1 - alpha) * acc_ang[i]
    return ang


def ml_axis(G, active):
    """eixo de flexão (ML) = componente principal do giroscópio durante o movimento"""
    u, sv, vt = np.linalg.svd(G[active] - G[active].mean(0), full_matrices=False)
    return vt[0]


# ---------------------------------------------------------------- arquivos
def find_files(folder, nome):
    fs_ = glob.glob(f"{folder}/*")
    low = lambda s: s.lower()
    kin = [f for f in fs_ if re.search(rf"kinem_{nome}[_\-. ]", low(f.split("/")[-1]))][0]

    def ph(seg_keys, kind):
        for f in fs_:
            b = low(f.split("/")[-1])
            if re.match(rf"{nome}[_\-]", b) and kind in b and any(k in b for k in seg_keys):
                return f
        return None
    coxa = (ph(["coxa"], "acel"), ph(["coxa"], "gyro"))
    perna = (ph(["perna", "tornozelo"], "acel"), ph(["perna", "tornozelo"], "gyro"))
    return kin, coxa, perna


def process(folder, nome, plot=None):
    kin, coxa, perna = find_files(folder, nome)
    t, T, C, M, L5 = load_kinem(kin)
    K = kinem_angles(t, T, C, M, L5)
    out = dict(nome=nome, t=t, K=K)
    # checa se os arquivos de coxa e perna estão trocados: compara a correlação de
    # sincronização de cada celular com a velocidade angular de cada segmento do Kinem
    def sync_score(files, wref):
        tp, A, G = load_phone(*files)
        return xcorr_lag(wref, np.degrees(np.linalg.norm(G, axis=1)))[1]
    direto = sync_score(coxa, K["w_th"]) + sync_score(perna, K["w_sh"])
    trocado = sync_score(perna, K["w_th"]) + sync_score(coxa, K["w_sh"])
    out["trocado"] = bool(trocado > direto + 0.1)
    if out["trocado"]:
        coxa, perna = perna, coxa
    phones = {}
    for seg, files, wref, tref in [("coxa", coxa, K["w_th"], K["tilt_th"]),
                                   ("perna", perna, K["w_sh"], K["tilt_sh"])]:
        tp, A, G = load_phone(*files)
        wp = np.degrees(np.linalg.norm(G, axis=1))
        lag0, cc = xcorr_lag(wref, wp)               # sincronização grossa (magnitude)
        # eixo ML e refinamento com a velocidade angular sagital (com sinal)
        on = lambda L: (np.column_stack([np.interp(t + L, tp, A[:, i], left=np.nan, right=np.nan) for i in range(3)]),
                        np.column_stack([np.interp(t + L, tp, G[:, i], left=np.nan, right=np.nan) for i in range(3)]))
        A_, G_ = on(lag0)
        ok = ~np.isnan(G_[:, 0])
        act = ok & (np.abs(np.gradient(tref, 1 / FS)) > 20)
        ax = ml_axis(G_, act)
        wk = np.gradient(tref, 1 / FS)
        wpm = np.degrees(np.nan_to_num(G_) @ ax)
        if np.corrcoef(wk[ok], wpm[ok])[0, 1] < 0:   # convenção de sinal anatômica
            ax = -ax; wpm = -wpm
        dl, cc2 = xcorr_lag(np.where(ok, wk, 0), np.where(ok, wpm, 0), max_lag_s=1.5)
        lag = lag0 + dl if cc2 > 0.3 else lag0   # só refina se a correlação for confiável
        A_, G_ = on(lag)
        phones[seg] = dict(A=A_, G=G_, lag=lag, cc=cc2, ax=ax)
    out["lags"] = {s_: (round(phones[s_]["lag"], 2), round(phones[s_]["cc"], 2)) for s_ in phones}
    valid = ~np.isnan(phones["coxa"]["G"][:, 0]) & ~np.isnan(phones["perna"]["G"][:, 0])
    out["valid"] = valid
    iv = np.where(valid)[0]
    quiet = np.zeros(len(t), bool); quiet[iv[0]:iv[0] + int(2 * FS)] = True
    fill = lambda X: np.where(np.isnan(X), 0, X)
    tilts, fronts = {}, {}
    for seg, p in phones.items():
        A_, G_ = fill(p["A"]), fill(p["G"])
        tilts[seg] = segment_tilt(A_, G_, quiet, p["ax"])
        ap_ax = np.cross(p["ax"], unit(A_[quiet].mean(0)))
        # frontal: só acelerômetro (rotação pequena e lenta; giroscópio integrado só traria deriva)
        fronts[seg] = segment_tilt(lp(A_, 2), G_, quiet, ap_ax, alpha=0.0)
    knee = tilts["coxa"] - tilts["perna"]
    if np.nanmean(knee[(K["flex"] > 30) & valid]) < 0:
        knee = -knee
    knee = knee - np.median(knee[quiet])
    shank_c = fronts["perna"].copy()
    fr = fronts["perna"] - fronts["coxa"]
    fr = fr - np.nanmedian(fr[K["pre"] & valid]) if (K["pre"] & valid).sum() > 20 else fr - np.median(fr[quiet])
    cyc_mask = valid & (K["flex"] > 25)
    if K["plat"] is not None:
        cyc_mask &= t > K["plat"][1] + 2
    if cyc_mask.sum() > 50 and np.corrcoef(fr[cyc_mask], K["frontal"][cyc_mask])[0, 1] < 0:
        fr = -fr
    if cyc_mask.sum() > 50 and np.corrcoef(shank_c[cyc_mask], K["shank_fr"][cyc_mask])[0, 1] < 0:
        shank_c = -shank_c
    knee[~valid] = np.nan; fr[~valid] = np.nan; shank_c[~valid] = np.nan
    out["P"] = dict(flex=lp_final(knee), frontal=lp_final(fr), shank_fr=lp_final(shank_c))
    for k_ in ("flex", "frontal", "shank_fr"):
        K[k_] = lp_final(K[k_])
    # ciclos de teste
    t_start = K["plat"][1] + 5 if K["plat"] else 5
    sig = np.where((t > t_start) & valid, K["flex"], 0)
    pk, _ = find_peaks(sig, prominence=15, distance=int(1.5 * FS))
    rows = []
    for i, p in enumerate(pk):
        w = (t > t[p] - 0.6) & (t < t[p] + 0.6)
        w2 = (t > t[p] - 1.5) & (t < t[p] + 1.5)
        wz = (t > t[p] - 2.5) & (t < t[p] - 1.8)   # em pé, logo antes da descida
        z0 = lambda x: x[w] - np.nanmedian(x[wz])
        kf, pf = z0(K["frontal"]), z0(out["P"]["frontal"])
        ks, ps = z0(K["shank_fr"]), z0(out["P"]["shank_fr"])
        wb = (t > t[p] - 2.5) & (t < t[p])   # vale antes da descida
        pc = np.nanmax(out["P"]["flex"][w])
        rows.append(dict(
            participante=nome, ciclo=i + 1, t=round(t[p], 2),
            flex_kinem=K["flex"][p], flex_cel=pc,
            excursao_kinem=K["flex"][p] - np.nanmin(K["flex"][wb]),
            excursao_cel=pc - np.nanmin(out["P"]["flex"][wb]),
            frontal_kinem=kf[np.nanargmax(np.abs(kf))],
            frontal_cel=pf[np.nanargmax(np.abs(pf))],
            incl_perna_kinem=ks[np.nanargmax(np.abs(ks))],
            incl_perna_cel=ps[np.nanargmax(np.abs(ps))],
            salto_marcador=bool(np.any(np.abs(np.diff(K["thigh_len"][w2])) > 0.01)),
        ))
    df = pd.DataFrame(rows)
    if len(df):
        # só repetições de verdade: excursão de flexão > 20° no Kinem
        df = df[df.excursao_kinem > 20].reset_index(drop=True)
        # sem platô detectado: descarta o 1º pico se ele estiver isolado (movimento de preparação, não repetição)
        if len(df) > 3:   # 1º pico isolado = movimento antes do teste, não repetição
            gaps = np.diff(df.t.values)
            if gaps[0] > 1.8 * np.median(gaps[1:]):
                df = df.iloc[1:].reset_index(drop=True)
        df["ciclo"] = np.arange(1, len(df) + 1)
    out["ciclos"] = df
    if K["plat"]:
        m = (t > K["plat"][0] + 1) & (t < K["plat"][1] - 1) & valid
        out["platô"] = (np.nanmean(K["flex"][m]), np.nanmean(out["P"]["flex"][m]))
    return out


if __name__ == "__main__":
    folder = sys.argv[1]
    for nome in sys.argv[2:]:
        o = process(folder, nome)
        print(nome, "trocado:", o["trocado"], o["lags"], o.get("platô"))
        print(o["ciclos"].round(1).to_string())
