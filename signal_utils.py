"""
signal_utils.py
────────────────
Funções puras de leitura, sincronização e processamento de sinais para o
Visualizador de Sinais (Y-Balance & Step-Down). Não dependem do Streamlit,
o que facilita testes unitários e reuso.
"""

from __future__ import annotations

import io
import re
import unicodedata

import numpy as np
import pandas as pd
from scipy import interpolate
from scipy import signal as sp_signal
from scipy.spatial.transform import Rotation as _Rotation

NONE_LABEL = "— nenhum —"


# ──────────────────────────────────────────────
# Normalização de texto / nomes de coluna
# ──────────────────────────────────────────────

def norm(s) -> str:
    """Minúsculas + remove acentos, para comparação robusta de nomes."""
    return "".join(
        c for c in unicodedata.normalize("NFD", str(s).lower())
        if unicodedata.category(c) != "Mn"
    )


def col_default(cols: list[str], keywords: list[str]) -> int:
    """Índice da primeira coluna cujo nome contém algum keyword (normalizado)."""
    normed_cols = [norm(c) for c in cols]
    for kw in keywords:
        kw_n = norm(kw)
        for i, cn in enumerate(normed_cols):
            if kw_n in cn:
                return i
    return 0


def best_match(names: list[str], *kw_sets: tuple[str, ...], exclude: tuple[str, ...] = ()) -> int:
    """
    Índice (1-based, deslocado por NONE_LABEL na frente da lista) do primeiro
    nome que contém todas as palavras-chave de algum kw_set, em ordem de
    prioridade dos kw_sets — pulando qualquer nome que contenha alguma
    palavra de 'exclude' (evita, por exemplo, que um arquivo do L5 chamado
    por engano com "perna" no nome seja sugerido pro grupo Tornozelo).
    """
    for kws in kw_sets:
        for i, n in enumerate(names):
            nl = n.lower()
            if any(x in nl for x in exclude):
                continue
            if all(k in nl for k in kws):
                return i + 1
    return 0


# ──────────────────────────────────────────────
# Leitura de arquivos
# ──────────────────────────────────────────────

def try_numeric(series: pd.Series) -> pd.Series:
    """Converte série para numérico, aceitando vírgula decimal."""
    try:
        return pd.to_numeric(
            series.astype(str).str.replace(",", ".", regex=False), errors="coerce"
        )
    except Exception:
        return pd.to_numeric(series, errors="coerce")


def load_file(uploaded_file) -> pd.DataFrame | None:
    """
    Tenta várias combinações de encoding/separador até conseguir ler um CSV/TXT
    com mais de uma coluna, convertendo colunas numéricas quando possível.
    """
    content = uploaded_file.read()
    uploaded_file.seek(0)

    for enc in ["utf-8-sig", "utf-8", "latin-1", "cp1252", "iso-8859-1"]:
        for sep in [";", ",", "\t", r"\s+"]:
            try:
                df = pd.read_csv(
                    io.BytesIO(content), sep=sep, engine="python",
                    encoding=enc, on_bad_lines="skip",
                )
            except Exception:
                continue
            if df.shape[1] <= 1:
                continue
            for col in df.columns:
                conv = try_numeric(df[col])
                if conv.notna().sum() > len(df) * 0.5:
                    df[col] = conv
            return df
    return None


def numeric_cols(df: pd.DataFrame) -> list[str]:
    return df.select_dtypes(include=[np.number]).columns.tolist()


# ──────────────────────────────────────────────
# Classificação / rotulagem de colunas
# ──────────────────────────────────────────────

_AXIS_EXCLUDE_TERMS = ("abs", "magnitude", "length", "norma", "mag", "len", "norm")
_AXIS_RE = re.compile(r'(?:^|[_\s\(])([xyz])(?:[_\s\)]|$)')
_SUFFIX_AXIS_RE = re.compile(r'[xyz]$')
_LENGTH_COL_RE = re.compile(r'\bl\(')


def is_xyz_col(col: str) -> bool:
    """True se a coluna representar um eixo X, Y ou Z (exclui abs/magnitude/etc.)."""
    cn = norm(col).lower()
    if any(term in cn for term in _AXIS_EXCLUDE_TERMS):
        return False
    return bool(_AXIS_RE.search(cn))


def axis_label(fname, col, kinem_ref, l5_acc, l5_gyr, knee_acc, knee_gyr) -> str:
    """
    Rótulo anatômico do eixo (ex.: 'Vertical', 'ML', 'AP').

    Celular:  X = Mediolateral, Y = Vertical, Z = Anteroposterior
    Kinem:    X = Mediolateral, Y = Anteroposterior, Z = Vertical
    """
    cn = norm(col)

    axis = None
    for ax in ("x", "y", "z"):
        if f"({ax})" in cn:
            axis = ax
            break
    if axis is None:
        for ax in ("z", "y", "x"):  # 'z' primeiro para não confundir com "kx"
            if cn.rstrip().endswith(ax):
                axis = ax
                break
    if axis is None:
        return ""

    is_l5_phone = fname in (l5_acc, l5_gyr)
    is_knee_phone = fname in (knee_acc, knee_gyr)
    is_kinem = fname == kinem_ref

    if is_l5_phone:
        mapping = {"x": "ML", "y": "Vertical", "z": "AP"}
    elif is_knee_phone:
        mapping = {"x": "AP", "y": "Vertical", "z": "ML"}
    elif is_kinem:
        mapping = {"x": "ML", "y": "AP", "z": "Vertical"}
    else:
        return ""

    return mapping.get(axis, "")


def display_col_name(fname, col, kinem_ref, l5_acc, l5_gyr, knee_acc, knee_gyr) -> str:
    """Nome original da coluna + rótulo anatômico entre parênteses, quando houver."""
    lbl = axis_label(fname, col, kinem_ref, l5_acc, l5_gyr, knee_acc, knee_gyr)
    return f"{col}  ({lbl})" if lbl else col


def classify_trace(fname, col, kinem_ref, l5_acc, l5_gyr, knee_acc, knee_gyr) -> str:
    """Classifica um traço como 'l5', 'joelho' ou 'outro'."""
    if fname in (l5_acc, l5_gyr):
        return "l5"
    if fname in (knee_acc, knee_gyr):
        return "joelho"
    if fname == kinem_ref:
        cn = norm(col)
        if "l5" in cn or "l 5" in cn:
            return "l5"
        if any(k in cn for k in ("condilo", "joelho", "knee", "patela")):
            return "joelho"
    return "outro"


def kinem_cols_for_body(df: pd.DataFrame, *body_keywords: str) -> list[str]:
    """
    Colunas do Kinem pertencentes a uma região anatômica.

    Inclui colunas cujo nome contém algum body_keyword E (termina em X/Y/Z
    ou contém (X)/(Y)/(Z)). Exclui comprimento ("l("), valores absolutos e
    métricas 2D.
    """
    result = []
    for col in df.columns:
        cn = norm(col).lower().strip()
        if not any(kw in cn for kw in body_keywords):
            continue
        if "abs" in cn or "length" in cn or "#2d" in cn or _LENGTH_COL_RE.search(cn):
            continue
        has_paren_axis = any(f"({ax})" in cn for ax in ("x", "y", "z"))
        has_suffix_axis = bool(_SUFFIX_AXIS_RE.search(cn))
        if has_paren_axis or has_suffix_axis:
            result.append(col)
    return result


# ──────────────────────────────────────────────
# Eixo de tempo / reamostragem
# ──────────────────────────────────────────────

_TIME_MS_NAMES = {"tempoms", "tempo_ms", "time_ms", "timestamp_ms"}
_TIME_S_NAMES = {"time", "tempo", "t", "timestamp", "tempo (s)", "time (s)"}


def detect_time_axis(df: pd.DataFrame):
    """
    Detecta a coluna de tempo. Retorna (tempo_em_segundos, nome_coluna)
    ou (None, None) se nenhuma coluna reconhecida for encontrada.
    """
    for col in df.columns:
        cl = str(col).lower().strip()
        if cl in _TIME_MS_NAMES:
            return df[col].values.astype(float) / 1000.0, col
        if cl in _TIME_S_NAMES:
            return df[col].values.astype(float), col
    return None, None


def resample_to_regular(df: pd.DataFrame, fs_target: float):
    """
    Reamostra df para uma grade regular em fs_target Hz, usando o eixo de
    tempo real detectado. Retorna (df_reamostrado, fs_original, descrição).
    """
    t, time_col = detect_time_axis(df)
    if t is None:
        return df, None, "sem coluna de tempo (não reamostrado)"

    data_cols = [c for c in df.columns if c != time_col]
    t_norm = t - t[0]
    duration = t_norm[-1]
    fs_orig = (len(t) - 1) / duration if duration > 0 else fs_target

    n_target = max(2, int(round(duration * fs_target)))
    t_target = np.linspace(0, duration, n_target)

    result = {}
    for col in data_cols:
        y = df[col].values
        if np.issubdtype(np.array(y).dtype, np.number):
            y = np.where(np.isnan(y.astype(float)), 0.0, y.astype(float))
            f_interp = interpolate.interp1d(
                t_norm, y, kind="linear", bounds_error=False, fill_value="extrapolate",
            )
            result[col] = f_interp(t_target)

    return pd.DataFrame(result), fs_orig, f"~{fs_orig:.0f} Hz → {fs_target} Hz"


# ──────────────────────────────────────────────
# Filtros
# ──────────────────────────────────────────────

def apply_detrend(df: pd.DataFrame) -> pd.DataFrame:
    result = df.copy()
    for col in numeric_cols(df):
        result[col] = sp_signal.detrend(df[col].fillna(0).values)
    return result


def apply_lowpass(df: pd.DataFrame, fs: float, cutoff_hz: float, order: int = 4) -> pd.DataFrame:
    result = df.copy()
    nyq = fs / 2.0
    if cutoff_hz >= nyq:
        return result
    sos = sp_signal.butter(order, cutoff_hz / nyq, btype="low", output="sos")
    for col in numeric_cols(df):
        y = df[col].fillna(0).values
        result[col] = sp_signal.sosfiltfilt(sos, y)
    return result


def lowpass_array(series: np.ndarray | None, fs: float, cutoff_hz: float, order: int = 4) -> np.ndarray | None:
    """
    Mesmo filtro passa-baixa Butterworth de apply_lowpass, mas pra um array
    1D avulso (não DataFrame) — usado antes de derivar (velocidade/jerk),
    já que derivar amplifica ruído de alta frequência e um sinal filtrado
    antes de derivar fica bem mais interpretável.
    """
    if series is None:
        return None
    nyq = fs / 2.0
    if cutoff_hz >= nyq:
        return series
    sos = sp_signal.butter(order, cutoff_hz / nyq, btype="low", output="sos")
    return sp_signal.sosfiltfilt(sos, np.nan_to_num(series))


# ──────────────────────────────────────────────
# Detecção de pico / sincronização
# ──────────────────────────────────────────────

def _impact_envelope(v, fs: float = 100.0) -> np.ndarray:
    """Envelope de impacto: valor absoluto do sinal filtrado passa-alta."""
    v = np.asarray(v, dtype=float)
    if len(v) < 12:
        return np.abs(v - np.mean(v))
    nyq = fs / 2.0
    cutoff = min(1.0, nyq * 0.95)
    sos = sp_signal.butter(2, cutoff / nyq, btype="high", output="sos")
    return np.abs(sp_signal.sosfiltfilt(sos, v))


def find_highest_peak(series: pd.Series, search_end: int, fs: float = 100.0, search_start: int = 0) -> int:
    """
    Índice do pico de maior amplitude no envelope de impacto, dentro da
    janela [search_start, search_end). Use search_start > 0 pra ignorar um
    pico anterior (ex.: um movimento preparatório antes do evento principal)
    e sincronizar num pico posterior.
    """
    raw = try_numeric(series).fillna(0).values[search_start:search_end].astype(float)
    if len(raw) == 0:
        return search_start
    vals = _impact_envelope(raw, fs)
    max_val = vals.max()
    if max_val == 0:
        return search_start + int(np.argmax(vals))
    peaks, _ = sp_signal.find_peaks(vals, prominence=max_val * 0.30)
    if len(peaks) == 0:
        return search_start + int(np.argmax(vals))
    return search_start + int(peaks[np.argmax(vals[peaks])])


def _local_corr(kinem_vals, phone_vals, kinem_peak: int, phone_peak: int, fs: float) -> float:
    """Correlação local (±1s) entre os envelopes de impacto ao redor de dois picos candidatos."""
    win = int(fs)
    ks, ke = max(0, kinem_peak - win), min(len(kinem_vals), kinem_peak + win)
    ps, pe = max(0, phone_peak - win), min(len(phone_vals), phone_peak + win)
    k_seg = _impact_envelope(kinem_vals[ks:ke], fs)
    p_seg = _impact_envelope(phone_vals[ps:pe], fs)
    n = min(len(k_seg), len(p_seg))
    if n < 4:
        return 0.0
    k_seg, p_seg = k_seg[:n], p_seg[:n]
    if k_seg.std() == 0 or p_seg.std() == 0:
        return 0.0
    return float(abs(np.corrcoef(k_seg, p_seg)[0, 1]))


def find_sync_xcorr(kinem_ser, phone_ser, kinem_peak: int, search_end: int, fs: float) -> int:
    """
    Estima o índice de pico do sinal do celular que melhor corresponde ao pico
    do Kinem, combinando detecção de pico simples e correlação cruzada;
    escolhe o candidato com maior correlação local.
    """
    k_vals = try_numeric(kinem_ser).fillna(0).values.astype(float)
    p_vals = try_numeric(phone_ser).fillna(0).values[:search_end].astype(float)

    p_simple = find_highest_peak(pd.Series(p_vals), len(p_vals), fs)

    half_tpl = int(2 * fs)
    k_start = max(0, kinem_peak - half_tpl)
    k_end = min(len(k_vals), kinem_peak + half_tpl)
    k_seg = k_vals[k_start:k_end]

    p_xcorr = None
    if len(p_vals) >= len(k_seg) + 1 and len(k_seg) >= 4:
        ref_env = _impact_envelope(k_seg, fs)
        phone_env = _impact_envelope(p_vals, fs)
        corr = np.correlate(phone_env, ref_env, mode="valid")
        lag = int(np.argmax(corr))
        candidate = lag + (kinem_peak - k_start)
        if 0 <= candidate < search_end:
            p_xcorr = candidate

    if p_xcorr is None:
        return p_simple

    c_simple = _local_corr(k_vals, p_vals, kinem_peak, p_simple, fs)
    c_xcorr = _local_corr(k_vals, p_vals, kinem_peak, p_xcorr, fs)
    return p_xcorr if c_xcorr > c_simple else p_simple


# ──────────────────────────────────────────────
# Alinhamento entre arquivos
# ──────────────────────────────────────────────

def get_aligned_data(files_data: dict, offsets: dict, peak_ref: int, ref_file: str | None = None):
    """
    Alinha todos os arquivos usando os offsets calculados, recortando para a
    janela comum. ref_file define o fim da janela (comprimento de referência);
    arquivos mais curtos que a janela são preenchidos com NaN.

    Retorna (dict_alinhado, eixo_x_em_amostras, mensagem_info) ou
    (None, None, mensagem_erro) se não houver sobreposição.
    """
    common_start = int(max(offsets.get(f, 0) for f in files_data))

    if ref_file and ref_file in files_data:
        common_end = int(offsets.get(ref_file, 0) + len(files_data[ref_file]))
    else:
        common_end = int(min(offsets.get(f, 0) + len(df) for f, df in files_data.items()))

    if common_start >= common_end:
        return None, None, "Sem sobreposição após sincronização."

    n = common_end - common_start
    aligned = {}
    short_files = []

    for fname, df in files_data.items():
        s = offsets.get(fname, 0)
        i_start, i_end = int(common_start - s), int(common_end - s)
        a_start, a_end = max(0, i_start), min(len(df), i_end)

        num_cols = [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c])]
        chunk = df.iloc[a_start:a_end][num_cols].reset_index(drop=True)

        pad_before = a_start - i_start
        pad_after = n - pad_before - len(chunk)

        if pad_before > 0 or pad_after > 0:
            short_files.append(f"{fname} (faltam {max(0, pad_after)} amostras no fim)")
            rows = {
                col: np.concatenate([
                    np.full(pad_before, np.nan),
                    chunk[col].values,
                    np.full(max(0, pad_after), np.nan),
                ])
                for col in num_cols
            }
            aligned[fname] = pd.DataFrame(rows)
        else:
            aligned[fname] = chunk

    peak_in_window = int(peak_ref - common_start)
    x_axis = np.arange(n) - peak_in_window
    info = f"Janela: **{n} amostras** ({n/100:.1f} s) | pico em **x = 0**"
    if short_files:
        info += f"  ⚠️ arquivos mais curtos que o Kinem: {', '.join(short_files)}"
    return aligned, x_axis, info


# ──────────────────────────────────────────────
# Ângulo do joelho
# ──────────────────────────────────────────────

# Mapeamento de eixo do celular → rótulo anatômico, por "papel" do sensor.
# 'l5': sensor na lombar. 'limb': sensor em segmento de membro (coxa, tornozelo).
PHONE_AXIS_ROLES = {
    "l5": {"x": "ML", "y": "Vertical", "z": "AP"},
    "limb": {"x": "AP", "y": "Vertical", "z": "ML"},
}

# Para cada plano anatômico: quais dois eixos do acelerômetro formam o plano
# (referência de gravidade) e qual eixo do giroscópio gira nesse plano.
# Sagital (flexão/extensão) gira em torno do eixo ML; frontal (valgo/varo)
# gira em torno do eixo AP. O plano transverso (rotação interna/externa) NÃO
# tem componente de gravidade própria — o acelerômetro não enxerga rotação em
# torno do eixo vertical — por isso não entra nesse esquema (ver
# knee_rotation_from_phone, que usa só giroscópio, sem correção).
_PHONE_PLANE_CONFIG = {
    "sagittal": {"accel_a": "AP", "accel_b": "Vertical", "gyro_axis": "ML"},
    "frontal": {"accel_a": "ML", "accel_b": "Vertical", "gyro_axis": "AP"},
}


def phone_axis_col(df: pd.DataFrame, role: str, target_label: str) -> str | None:
    """
    Nome da coluna X/Y/Z do celular que corresponde a um rótulo anatômico
    ('Vertical', 'AP' ou 'ML'), dado o papel do sensor ('l5' ou 'limb').
    """
    mapping = PHONE_AXIS_ROLES.get(role, {})
    for raw_axis, lbl in mapping.items():
        if lbl != target_label:
            continue
        for col in df.columns:
            if norm(col) == raw_axis:
                return col
    return None


def complementary_angle(acc_df: pd.DataFrame, gyro_df: pd.DataFrame, fs: float,
                         role: str = "limb", plane: str = "sagittal",
                         alpha: float = 0.98) -> np.ndarray | None:
    """
    Ângulo de inclinação de um segmento (coxa ou tornozelo) via filtro
    complementar: fusão do ângulo estimado pelo acelerômetro (atan2 entre os
    dois componentes do plano escolhido, referência de gravidade) com a
    integração do giroscópio no eixo perpendicular a esse plano.

    plane: 'sagittal' (flexão/extensão, eixo de giro ML) ou
    'frontal' (valgo/varo do segmento, eixo de giro AP).

    Retorna array de ângulo em graus, ou None se as colunas necessárias não
    forem encontradas. É um ângulo relativo (não calibrado clinicamente),
    útil para comparar o formato do movimento entre coxa e tornozelo.
    """
    cfg = _PHONE_PLANE_CONFIG[plane]
    a_col = phone_axis_col(acc_df, role, cfg["accel_a"])
    b_col = phone_axis_col(acc_df, role, cfg["accel_b"])
    gyro_col = phone_axis_col(gyro_df, role, cfg["gyro_axis"])
    if a_col is None or b_col is None or gyro_col is None:
        return None

    a = try_numeric(acc_df[a_col]).fillna(0).values.astype(float)
    b = try_numeric(acc_df[b_col]).fillna(0).values.astype(float)
    gyro = try_numeric(gyro_df[gyro_col]).fillna(0).values.astype(float)

    n = min(len(a), len(b), len(gyro))
    if n == 0:
        return None
    a, b, gyro = a[:n], b[:n], gyro[:n]

    angle_acc = np.degrees(np.arctan2(a, b))
    gyro_dps = np.degrees(gyro)  # assume giroscópio em rad/s (padrão de smartphones)

    dt = 1.0 / fs
    theta = np.empty(n)
    theta[0] = angle_acc[0]
    for i in range(1, n):
        gyro_estimate = theta[i - 1] + gyro_dps[i] * dt
        theta[i] = alpha * gyro_estimate + (1.0 - alpha) * angle_acc[i]
    return theta


def knee_angle_from_phone(thigh_acc: pd.DataFrame, thigh_gyro: pd.DataFrame,
                          shank_acc: pd.DataFrame, shank_gyro: pd.DataFrame,
                          fs: float, alpha: float = 0.98) -> np.ndarray | None:
    """
    Ângulo relativo do joelho estimado pelos celulares no plano sagital
    (flexão/extensão): diferença entre o ângulo da coxa e o do tornozelo,
    cada um calculado por filtro complementar (fusão acelerômetro + giroscópio).
    """
    return knee_angle_from_phone_plane(thigh_acc, thigh_gyro, shank_acc, shank_gyro, fs,
                                       plane="sagittal", alpha=alpha)


def knee_angle_from_phone_plane(thigh_acc: pd.DataFrame, thigh_gyro: pd.DataFrame,
                                shank_acc: pd.DataFrame, shank_gyro: pd.DataFrame,
                                fs: float, plane: str = "sagittal",
                                alpha: float = 0.98) -> np.ndarray | None:
    """
    Ângulo relativo do joelho estimado pelos celulares num plano específico
    ('sagittal' ou 'frontal'): diferença entre o ângulo da coxa e o do
    tornozelo nesse plano, cada um via filtro complementar. Sinal preservado
    (pode ficar negativo) — ver knee_angle_direction_note() para orientação
    de qual lado é qual.
    """
    thigh_angle = complementary_angle(thigh_acc, thigh_gyro, fs, role="limb", plane=plane, alpha=alpha)
    shank_angle = complementary_angle(shank_acc, shank_gyro, fs, role="limb", plane=plane, alpha=alpha)
    if thigh_angle is None or shank_angle is None:
        return None
    n = min(len(thigh_angle), len(shank_angle))
    return thigh_angle[:n] - shank_angle[:n]


def hip_angle_from_phone_plane(l5_acc: pd.DataFrame, l5_gyro: pd.DataFrame,
                               thigh_acc: pd.DataFrame, thigh_gyro: pd.DataFrame,
                               fs: float, plane: str = "sagittal",
                               alpha: float = 0.98) -> np.ndarray | None:
    """
    Ângulo relativo do quadril (tronco vs coxa) estimado pelos celulares num
    plano específico ('sagittal' ou 'frontal'): diferença entre o ângulo do
    L5 e o da coxa nesse plano, cada um via filtro complementar. Mesma
    lógica de knee_angle_from_phone_plane, mas usando o par L5/Coxa em vez
    de Coxa/Tornozelo — o L5 usa role='l5' (mapeamento de eixo diferente do
    celular no membro).
    """
    l5_angle = complementary_angle(l5_acc, l5_gyro, fs, role="l5", plane=plane, alpha=alpha)
    thigh_angle = complementary_angle(thigh_acc, thigh_gyro, fs, role="limb", plane=plane, alpha=alpha)
    if l5_angle is None or thigh_angle is None:
        return None
    n = min(len(l5_angle), len(thigh_angle))
    return l5_angle[:n] - thigh_angle[:n]


def knee_rotation_from_phone(thigh_gyro: pd.DataFrame, shank_gyro: pd.DataFrame,
                             fs: float, role: str = "limb") -> np.ndarray | None:
    """
    Estimativa (pouco confiável) da rotação interna/externa do joelho pelos
    celulares: integração pura do giroscópio no eixo vertical de cada
    segmento, sem nenhuma correção do acelerômetro (a gravidade não muda com
    rotação em torno do eixo vertical, então não há como corrigir a deriva).
    Tende a "escorregar" cada vez mais quanto mais longo o trecho analisado —
    use com cautela, principalmente fora de uma janela curta ao redor do pico.
    """
    thigh_col = phone_axis_col(thigh_gyro, role, "Vertical")
    shank_col = phone_axis_col(shank_gyro, role, "Vertical")
    if thigh_col is None or shank_col is None:
        return None

    thigh_gyro_vals = try_numeric(thigh_gyro[thigh_col]).fillna(0).values.astype(float)
    shank_gyro_vals = try_numeric(shank_gyro[shank_col]).fillna(0).values.astype(float)
    n = min(len(thigh_gyro_vals), len(shank_gyro_vals))
    if n == 0:
        return None

    dt = 1.0 / fs
    thigh_yaw = np.cumsum(np.degrees(thigh_gyro_vals[:n])) * dt
    shank_yaw = np.cumsum(np.degrees(shank_gyro_vals[:n])) * dt
    return thigh_yaw - shank_yaw


_POS_COL_EXCLUDE = ("v(", "a(", "length", "#2d")


def position_xyz_cols(df: pd.DataFrame, *body_keywords: str) -> dict:
    """
    Colunas de posição (X, Y, Z) — sem v(), a(), Length nem #2D — de uma
    região anatômica do Kinem. Retorna {'X': col, 'Y': col, 'Z': col}
    (chaves ausentes se a coluna correspondente não for encontrada).
    """
    result: dict = {}
    for col in df.columns:
        cn = norm(col).lower().strip()
        if not any(kw in cn for kw in body_keywords):
            continue
        if any(tok in cn for tok in _POS_COL_EXCLUDE):
            continue
        if cn.endswith("x"):
            result.setdefault("X", col)
        elif cn.endswith("y"):
            result.setdefault("Y", col)
        elif cn.endswith("z"):
            result.setdefault("Z", col)
    return result


def knee_angle_from_kinem(df: pd.DataFrame, hip_keywords: tuple, knee_keywords: tuple,
                          ankle_keywords: tuple) -> np.ndarray | None:
    """
    Ângulo de flexão do joelho "ótico" (3D completo), calculado a partir das
    posições 3D do Kinem: vetor coxa (quadril→joelho) e vetor perna
    (joelho→tornozelo). 0° = perna estendida (vetores colineares); aumenta
    com a flexão. Mistura qualquer componente fora do plano sagital (valgo/
    varo, rotação) — para isolar só a flexão/extensão, use
    knee_angle_from_kinem_plane(..., plane="sagittal").
    """
    thigh_vec, shank_vec = _kinem_segment_vectors(df, hip_keywords, knee_keywords, ankle_keywords)
    if thigh_vec is None:
        return None
    return _vector_angle_deg(thigh_vec, shank_vec)


# No Kinem: X = Mediolateral, Y = Anteroposterior, Z = Vertical (ver axis_label).
# Cada plano anatômico usa duas dessas componentes, ignorando a terceira.
_KINEM_PLANE_AXES = {
    "sagittal": (1, 2),    # AP × Vertical — flexão/extensão (o que o celular mede)
    "frontal": (0, 2),     # ML × Vertical — valgo/varo
    "transverse": (0, 1),  # ML × AP — rotação interna/externa
}


def _kinem_segment_vectors(df: pd.DataFrame, hip_keywords: tuple, knee_keywords: tuple,
                           ankle_keywords: tuple):
    """Vetores 3D coxa (quadril→joelho) e perna (joelho→tornozelo) a partir do Kinem."""
    hip = position_xyz_cols(df, *hip_keywords)
    knee = position_xyz_cols(df, *knee_keywords)
    ankle = position_xyz_cols(df, *ankle_keywords)
    if not all(k in hip for k in "XYZ") or not all(k in knee for k in "XYZ") or not all(k in ankle for k in "XYZ"):
        return None, None

    hip_pos = np.column_stack([try_numeric(df[hip[a]]).values for a in "XYZ"]).astype(float)
    knee_pos = np.column_stack([try_numeric(df[knee[a]]).values for a in "XYZ"]).astype(float)
    ankle_pos = np.column_stack([try_numeric(df[ankle[a]]).values for a in "XYZ"]).astype(float)

    return knee_pos - hip_pos, ankle_pos - knee_pos


def _vector_angle_deg(v1: np.ndarray, v2: np.ndarray) -> np.ndarray:
    """Ângulo (graus, 0-180) entre dois conjuntos de vetores por amostra."""
    dot = np.sum(v1 * v2, axis=1)
    norm1 = np.linalg.norm(v1, axis=1)
    norm2 = np.linalg.norm(v2, axis=1)
    denom = norm1 * norm2
    cos_angle = np.divide(dot, denom, out=np.zeros_like(dot), where=denom != 0)
    cos_angle = np.clip(cos_angle, -1.0, 1.0)
    return np.degrees(np.arccos(cos_angle))


def _signed_planar_angle_deg(v1_2d: np.ndarray, v2_2d: np.ndarray) -> np.ndarray:
    """
    Ângulo assinado (-180° a 180°) entre dois vetores 2D por amostra, via
    atan2(produto vetorial, produto escalar). O sinal indica de que lado v2
    está em relação a v1 no plano — permite diferenciar valgo de varo, ou
    rotação interna de externa, em vez de só a magnitude.
    """
    cross = v1_2d[:, 0] * v2_2d[:, 1] - v1_2d[:, 1] * v2_2d[:, 0]
    dot = np.sum(v1_2d * v2_2d, axis=1)
    return np.degrees(np.arctan2(cross, dot))


def knee_angle_from_kinem_plane(df: pd.DataFrame, hip_keywords: tuple, knee_keywords: tuple,
                                ankle_keywords: tuple, plane: str = "sagittal",
                                signed: bool = False) -> np.ndarray | None:
    """
    Ângulo do joelho do Kinem projetado num único plano anatômico:
    'sagittal' (flexão/extensão — comparável ao ângulo do celular),
    'frontal' (valgo/varo) ou 'transverse' (rotação interna/externa).

    Por padrão (signed=False) retorna a magnitude (0° = segmentos colineares
    nesse plano, aumenta conforme o ângulo abre — bom pra sagital, onde só a
    quantidade de flexão importa). Com signed=True retorna um ângulo com
    sinal (-180° a 180°), preservando de que lado o desvio ocorre — use para
    frontal/transverso, onde a direção (valgo x varo, interna x externa)
    importa. Ver knee_angle_direction_note() para orientação de qual sinal
    corresponde a qual lado.
    """
    thigh_vec, shank_vec = _kinem_segment_vectors(df, hip_keywords, knee_keywords, ankle_keywords)
    if thigh_vec is None:
        return None
    i, j = _KINEM_PLANE_AXES[plane]
    v1, v2 = thigh_vec[:, [i, j]], shank_vec[:, [i, j]]
    if signed:
        return _signed_planar_angle_deg(v1, v2)
    return _vector_angle_deg(v1, v2)


def knee_angle_direction_note(plane: str) -> str:
    """
    Texto explicando, em termos matemáticos verificáveis, o que significa o
    sinal (positivo/negativo) de um ângulo de plano frontal ou transverso.
    A correspondência exata com valgo/varo ou rotação interna/externa
    depende da orientação dos eixos configurada no Kinem e de como os
    celulares foram fixados — não é possível garantir isso só a partir dos
    dados. Recomenda-se confirmar empiricamente: peça pro avaliado fazer um
    movimento conhecido (ex.: joelho pra dentro/pra fora de propósito) e veja
    pra que lado a curva se move.
    """
    if plane == "frontal":
        return ("Frontal: sinal positivo/negativo indica desvio medial (valgo) ou lateral (varo) "
                "do joelho — qual é qual depende da orientação dos eixos no seu setup. "
                "Confirme fazendo o avaliado desviar o joelho de propósito pra um lado conhecido.")
    if plane == "transverse":
        return ("Transverso: sinal positivo/negativo indica rotação interna ou externa da perna — "
                "qual é qual depende da orientação dos eixos no seu setup, e esse sinal em especial "
                "tende a \"derivar\" com o tempo (menos confiável). Confirme fazendo o avaliado girar "
                "a perna de propósito pra um lado conhecido.")
    return ""


def estimate_time_lag_from_peaks(reference: np.ndarray | None, target: np.ndarray | None,
                                 x_axis: np.ndarray, window_start: float, window_end: float,
                                 signed: bool = False) -> float | None:
    """
    Atraso (segundos) do pico de 'target' em relação ao pico de 'reference',
    dentro de uma janela de tempo — compara o instante em que cada sinal
    atinge seu valor máximo (ou máximo absoluto, se signed=True) na janela.
    Positivo = o pico de target ocorre DEPOIS do de reference (target está
    atrasado). Usado pra alinhar no tempo o ângulo do celular contra o
    Kinem, em planos onde o sensor sofre atraso mecânico (ex.: tecido mole).
    """
    if reference is None or target is None:
        return None
    n = min(len(reference), len(target), len(x_axis))
    mask = (x_axis[:n] >= window_start) & (x_axis[:n] <= window_end)
    x_w = x_axis[:n][mask]
    ref_w = reference[:n][mask]
    tgt_w = target[:n][mask]
    if signed:
        ref_w, tgt_w = np.abs(ref_w), np.abs(tgt_w)
    if len(x_w) < 3 or not np.any(~np.isnan(ref_w)) or not np.any(~np.isnan(tgt_w)):
        return None
    ref_peak_t = float(x_w[np.nanargmax(ref_w)])
    tgt_peak_t = float(x_w[np.nanargmax(tgt_w)])
    return tgt_peak_t - ref_peak_t


def apply_time_shift(series: np.ndarray | None, fs: float, lag_seconds: float | None) -> np.ndarray | None:
    """
    Desloca 'series' no tempo por -lag_seconds (compensa um atraso: se
    lag_seconds > 0, a série é adiantada). O deslocamento é em amostras
    inteiras (arredondado); as bordas que ficam sem dado viram NaN.
    """
    if series is None or lag_seconds is None or abs(lag_seconds) < 1e-6:
        return series
    shift_samples = int(round(lag_seconds * fs))
    n = len(series)
    shifted = np.full(n, np.nan)
    if shift_samples > 0:
        if shift_samples < n:
            shifted[: n - shift_samples] = series[shift_samples:]
    else:
        s = -shift_samples
        if s < n:
            shifted[s:] = series[: n - s]
    return shifted


def auto_calibration_window(reference: np.ndarray | None, x_axis: np.ndarray,
                            x_min: float, x_max: float, signed: bool = False,
                            half_width: float = 1.0) -> tuple:
    """
    Janela de calibração (início, fim) em segundos, ancorada ±half_width em
    torno do pico do sinal de referência — usada para calibrar a amplitude
    do celular contra o Kinem num trecho representativo do movimento
    (evitando a deriva de giroscópio fora do pico). signed=True usa o pico
    de magnitude absoluta (útil para frontal/transverso, que têm sinal).
    """
    if reference is None:
        return x_min, x_max
    n = min(len(reference), len(x_axis))
    seg = reference[:n]
    seg = np.abs(seg) if signed else seg
    if not np.any(~np.isnan(seg)):
        return x_min, x_max
    peak_idx = np.nanargmax(seg)
    peak_time = float(x_axis[:n][peak_idx])
    return max(x_min, peak_time - half_width), min(x_max, peak_time + half_width)


def fit_scale_gain(reference: np.ndarray | None, target: np.ndarray | None,
                    x_axis: np.ndarray, window_start: float, window_end: float,
                    clip: tuple = (0.1, 10.0)) -> float | None:
    """
    Fator de escala (ganho) que aproxima a amplitude de 'target' da de
    'reference' dentro de uma janela de tempo (em segundos relativos ao
    pico): gain = (faixa de reference) / (faixa de target), onde faixa =
    máximo - mínimo no trecho.

    Usa a amplitude pico-a-pico (não mínimos quadrados amostra-a-amostra)
    porque o sinal do celular costuma "derivar" fora do pico do movimento
    (deriva de integração do giroscópio); um ajuste ponto-a-ponto seria
    puxado por essa deriva. Focar na amplitude captura melhor o que
    realmente queremos corrigir: o quanto o celular subestima o movimento.

    Usado para calibrar a amplitude do ângulo do celular contra o Kinem
    (corrige desalinhamento de montagem / artefato de tecido mole, que
    tipicamente atenuam o sinal do celular por um fator ~constante).
    Retorna None se não houver dados suficientes na janela.
    """
    if reference is None or target is None:
        return None
    n = min(len(reference), len(target), len(x_axis))
    mask = (x_axis[:n] >= window_start) & (x_axis[:n] <= window_end)
    ref = reference[:n][mask]
    tgt = target[:n][mask]
    ref = ref[~np.isnan(ref)]
    tgt = tgt[~np.isnan(tgt)]
    if len(tgt) < 5 or len(ref) < 5:
        return None
    ref_range = np.nanmax(ref) - np.nanmin(ref)
    tgt_range = np.nanmax(tgt) - np.nanmin(tgt)
    if tgt_range <= 1e-6:
        return None
    gain = float(ref_range / tgt_range)
    return float(np.clip(gain, clip[0], clip[1]))


def segment_trial_phases(vertical_pos: np.ndarray | None, x_axis: np.ndarray,
                         t_start: float, t_end: float, onset_frac: float = 0.15,
                         max_lookback_before: float | None = None) -> dict | None:
    """
    Segmenta um trial em 3 fases usando o deslocamento vertical de um ponto
    (tipicamente L5): 'preparacao' (parado, antes do movimento começar),
    'descida' (do início do movimento até o ponto mais baixo) e 'subida'
    (do ponto mais baixo até a pessoa voltar perto da postura inicial —
    não até o fim da janela do trial, que costuma incluir um platô de
    descanso que pertence à preparação do PRÓXIMO trial, não à subida deste).

    onset_frac: fração do deslocamento total (baseline até o ponto mais
    baixo) usada como limiar pra marcar o início do movimento e também o
    retorno à postura inicial — evita que pequenas oscilações de ruído no
    começo/fim do trial sejam contadas como parte do movimento.

    max_lookback_before: limita a busca do "pico antes do fundo" (usado como
    referência pro início da descida) a, no máximo, essa quantidade de
    segundos antes do fundo — evita que um platô/trecho longo bem antes do
    trial (ex.: resíduo de uma calibração ou evento anterior) vire a
    referência errada de "onde a descida começa". None = sem limite (usa a
    janela inteira do trial, como antes).

    Retorna {'preparacao': (t0,t1), 'descida': (t1,t2), 'subida': (t2,t3)}
    ou None se não der pra segmentar (dados insuficientes ou sem descida
    clara nesse trial).
    """
    if vertical_pos is None:
        return None
    n = min(len(vertical_pos), len(x_axis))
    mask = (x_axis[:n] >= t_start) & (x_axis[:n] <= t_end)
    x_w = x_axis[:n][mask]
    y_w = vertical_pos[:n][mask]
    valid = ~np.isnan(y_w)
    if np.sum(valid) < 5:
        return None
    x_w, y_w = x_w[valid], y_w[valid]

    bottom_idx = int(np.nanargmin(y_w))
    t_bottom = float(x_w[bottom_idx])

    # Início da descida: usa como referência o pico mais alto realmente
    # alcançado ANTES do fundo (não só a média do início da janela) — mesma
    # lógica simétrica usada pro fim da subida, mais robusta a pequenas
    # diferenças de altura do platô de um trial pro outro. A busca desse
    # "pico antes do fundo" é limitada a max_lookback_before segundos, se
    # informado.
    if max_lookback_before is not None:
        lookback_start_idx = int(np.searchsorted(x_w, t_bottom - max_lookback_before))
        lookback_start_idx = max(0, min(lookback_start_idx, bottom_idx))
    else:
        lookback_start_idx = 0
    before_bottom = y_w[lookback_start_idx: bottom_idx + 1]
    local_top_before = float(np.nanmax(before_bottom))
    descent_range = local_top_before - y_w[bottom_idx]
    if descent_range <= 0:
        return None
    onset_thresh = onset_frac * descent_range
    departed = (local_top_before - before_bottom) >= onset_thresh
    onset_candidates = np.where(departed)[0]
    t_onset = float(x_w[lookback_start_idx + onset_candidates[0]]) if len(onset_candidates) else float(x_w[lookback_start_idx])

    # Fim da subida: mesma lógica, usando o pico mais alto realmente
    # alcançado DEPOIS do fundo (não a linha de base medida no início da
    # janela) — evita marcar o retorno cedo demais se o platô seguinte
    # estiver um pouco mais alto/baixo que a referência inicial.
    after_bottom = y_w[bottom_idx:]
    local_top_after = float(np.nanmax(after_bottom))
    ascent_range = local_top_after - y_w[bottom_idx]
    if ascent_range <= 0:
        t_return = float(x_w[-1])
    else:
        return_thresh = onset_frac * ascent_range
        recovered = (local_top_after - after_bottom) <= return_thresh
        return_candidates = np.where(recovered)[0]
        t_return = float(x_w[bottom_idx + return_candidates[0]]) if len(return_candidates) else float(x_w[-1])

    return {
        "preparacao": (float(x_w[0]), t_onset),
        "descida": (t_onset, t_bottom),
        "subida": (t_bottom, t_return),
    }


def detect_trial_windows(reference: np.ndarray | None, x_axis: np.ndarray,
                         min_distance_seconds: float = 2.0,
                         prominence_frac: float = 0.3,
                         search_start: float | None = None) -> list:
    """
    Detecta janelas de repetição (trials) a partir dos picos de um sinal de
    referência (tipicamente o ângulo sagital do Kinem, já zerado — cada pico
    de flexão = uma repetição). Cada janela vai do ponto médio entre um pico
    e o anterior até o ponto médio com o próximo (bordas da gravação para o
    primeiro/último pico).

    search_start: se informado, ignora picos antes desse instante (em
    segundos) — útil pra pular um trecho inicial que não é teste de
    verdade (ex.: calibração, movimento preparatório).

    Retorna lista de tuplas (start_seconds, end_seconds), uma por trial
    detectado. Lista vazia se não achar pelo menos 1 pico.
    """
    if reference is None or len(reference) == 0:
        return []
    n = min(len(reference), len(x_axis))
    seg = reference[:n]
    valid = ~np.isnan(seg)
    if search_start is not None:
        valid = valid & (x_axis[:n] >= search_start)
    if not np.any(valid):
        return []
    max_val = np.nanmax(seg[valid])
    if max_val <= 0:
        return []
    fs = 1.0 / np.median(np.diff(x_axis[:n])) if n > 1 else 100.0
    distance_samples = max(1, int(min_distance_seconds * fs))
    seg_search = np.where(valid, seg, 0.0)
    peaks, _ = sp_signal.find_peaks(
        np.nan_to_num(seg_search), distance=distance_samples, prominence=max_val * prominence_frac,
    )
    if len(peaks) == 0:
        return []

    peak_times = x_axis[:n][peaks]
    windows = []
    for i, pt in enumerate(peak_times):
        start = x_axis[:n][0] if i == 0 else (peak_times[i - 1] + pt) / 2
        end = x_axis[:n][-1] if i == len(peak_times) - 1 else (pt + peak_times[i + 1]) / 2
        windows.append((float(start), float(end)))
    return windows


def find_stable_plateau(series: np.ndarray | None, x_axis: np.ndarray,
                        search_start: float | None = None,
                        min_duration: float = 3.0, tol_frac: float = 0.08,
                        win_seconds: float = 1.0) -> tuple | None:
    """
    Acha o maior trecho contíguo, a partir de search_start, onde 'series'
    fica dentro de uma banda estreita (platô estável) — usado pra detectar
    automaticamente uma janela de calibração (ex.: joelho mantido num
    ângulo conhecido por alguns segundos), sem precisar que o usuário
    digite os instantes na mão.

    tol_frac: variação máxima tolerada dentro de uma janela deslizante de
    win_seconds, como fração da amplitude TOTAL da série (a partir de
    search_start) — se adapta à escala de cada sinal, em vez de um valor
    fixo em graus.
    min_duration: duração mínima (s) do platô pra ser considerado válido.

    Retorna (t_start, t_end) do platô mais longo encontrado, ou None se
    não achar nenhum trecho estável o bastante.
    """
    if series is None:
        return None
    n = min(len(series), len(x_axis))
    mask_search = np.ones(n, dtype=bool) if search_start is None else (x_axis[:n] >= search_start)
    if not np.any(mask_search):
        return None
    idx0 = np.where(mask_search)[0][0]
    y = series[idx0:n]
    x = x_axis[idx0:n]
    valid = ~np.isnan(y)
    if np.sum(valid) < 10:
        return None

    fs_local = 1.0 / np.median(np.diff(x)) if len(x) > 1 else 100.0
    win = max(3, int(win_seconds * fs_local))
    total_range = float(np.nanmax(y[valid]) - np.nanmin(y[valid]))
    if total_range <= 0:
        return None
    tol = tol_frac * total_range

    m = len(y)
    roll_range = np.full(m, np.inf)
    for i in range(0, max(0, m - win)):
        seg = y[i:i + win]
        if np.all(np.isnan(seg)):
            continue
        roll_range[i] = np.nanmax(seg) - np.nanmin(seg)
    stable = roll_range < tol

    best_start, best_len, cur_start, cur_len = None, 0, None, 0
    for i, v in enumerate(stable):
        if v:
            if cur_start is None:
                cur_start = i
            cur_len += 1
        else:
            if cur_len > best_len:
                best_len, best_start = cur_len, cur_start
            cur_start, cur_len = None, 0
    if cur_len > best_len:
        best_len, best_start = cur_len, cur_start
    if best_start is None:
        return None
    dur = best_len / fs_local
    if dur < min_duration:
        return None
    return float(x[best_start]), float(x[min(best_start + best_len, m - 1)])


def detect_first_drop(series: np.ndarray | None, x_axis: np.ndarray,
                      search_start: float | None = None,
                      drop_frac: float = 0.15, sustain_seconds: float = 0.3) -> float | None:
    """
    Acha o instante em que 'series' (tipicamente deslocamento vertical de
    um marcador) SE ESTABILIZA de volta perto do nível de repouso, depois
    de um trecho inicial diferente (parado alto, ou um evento qualquer
    antes do teste) — usado pra identificar onde o movimento de teste
    realmente começa, ignorando um trecho de preparação/calibração antes.

    A referência de "repouso" é a mediana da SEGUNDA METADE do trecho
    analisado (assume que a maior parte da gravação já reflete o padrão
    normal, e só um trecho inicial é diferente) — não assume se esse
    trecho inicial fica acima ou abaixo do repouso, funciona nos dois casos.

    drop_frac: fração do desvio-padrão total do sinal usada como limiar de
    proximidade ao repouso. sustain_seconds: quanto tempo precisa
    permanecer perto do repouso pra confirmar (evita confundir com um
    cruzamento breve por ruído).

    Retorna o instante (segundos) em que o sinal se estabiliza, ou None se
    não achar.
    """
    if series is None:
        return None
    n = min(len(series), len(x_axis))
    x = x_axis[:n]
    y = series[:n]
    mask = np.ones(n, dtype=bool) if search_start is None else (x >= search_start)
    if not np.any(mask):
        return None
    idx0 = np.where(mask)[0][0]
    x_w, y_w = x[idx0:], y[idx0:]
    valid = ~np.isnan(y_w)
    if np.sum(valid) < 20:
        return None

    fs = 1.0 / np.median(np.diff(x_w)) if len(x_w) > 1 else 100.0
    metade = len(y_w) // 2
    repouso = float(np.nanmedian(y_w[metade:][valid[metade:]])) if np.any(valid[metade:]) else float(np.nanmedian(y_w[valid]))
    total_range = float(np.nanmax(y_w[valid]) - np.nanmin(y_w[valid]))
    if total_range <= 0:
        return None
    thresh = drop_frac * total_range

    # Só procura o retorno DEPOIS que o sinal já tiver se afastado de forma
    # significativa do repouso pelo menos uma vez — sem isso, se a gravação
    # já começa perto do repouso (ex.: parado antes da calibração), a
    # função "acha" logo o próprio início, sem pular o trecho diferente.
    afastado = np.where(valid, np.abs(y_w - repouso) > 2 * thresh, False)
    if not np.any(afastado):
        return None
    idx_afastou = int(np.argmax(afastado))

    perto = np.where(valid, np.abs(y_w - repouso) <= thresh, False)
    sustain_samples = max(1, int(sustain_seconds * fs))
    for i in range(idx_afastou, len(perto) - sustain_samples):
        if np.all(perto[i:i + sustain_samples]):
            return float(x_w[i])
    return None


def compute_rom(series: np.ndarray | None, x_axis: np.ndarray,
                window_start: float, window_end: float) -> float | None:
    """ADM (amplitude de movimento) = máximo − mínimo de 'series' dentro de uma janela de tempo."""
    if series is None:
        return None
    n = min(len(series), len(x_axis))
    mask = (x_axis[:n] >= window_start) & (x_axis[:n] <= window_end)
    seg = series[:n][mask]
    seg = seg[~np.isnan(seg)]
    if len(seg) == 0:
        return None
    return float(np.nanmax(seg) - np.nanmin(seg))


def compute_derivative(series: np.ndarray | None, x_axis: np.ndarray) -> np.ndarray | None:
    """
    Deriva 'series' em relação ao tempo (ex.: ângulo → velocidade angular
    em graus/s; velocidade → aceleração/jerk). Usa diferenciação numérica
    (np.gradient), robusta o bastante pra sinais já reamostrados numa grade
    regular como os que este app usa.
    """
    if series is None:
        return None
    n = min(len(series), len(x_axis))
    if n < 2:
        return None
    dt = float(np.median(np.diff(x_axis[:n])))
    if dt <= 0:
        return None
    return np.gradient(series[:n], dt)


def time_to_peak(series: np.ndarray | None, x_axis: np.ndarray,
                 t_start: float, t_end: float, signed: bool = False) -> tuple:
    """
    Instante e valor do pico de 'series' dentro de uma janela — usado pra
    comparar QUANDO dois eventos acontecem (ex.: pico de valgo vs. pico de
    flexão), não só o quanto. signed=True usa o maior valor em módulo,
    preservando o sinal original (útil pra valgo/varo).
    Retorna (tempo_do_pico, valor_do_pico) — (None, None) se não der.
    """
    if series is None:
        return None, None
    n = min(len(series), len(x_axis))
    mask = (x_axis[:n] >= t_start) & (x_axis[:n] <= t_end)
    x_w, y_w = x_axis[:n][mask], series[:n][mask]
    valid = ~np.isnan(y_w)
    if np.sum(valid) == 0:
        return None, None
    x_w, y_w = x_w[valid], y_w[valid]
    idx = int(np.argmax(np.abs(y_w))) if signed else int(np.argmax(y_w))
    return float(x_w[idx]), float(y_w[idx])


def compute_rms(series: np.ndarray | None, x_axis: np.ndarray,
                t_start: float, t_end: float) -> float | None:
    """
    RMS (raiz quadrada média) de 'series' dentro de uma janela, em torno da
    própria média local do trecho — mede o quanto um sinal 'treme'/oscila
    dentro da janela, não sua distância de uma referência externa (por
    isso subtrai a média LOCAL antes de calcular, não um zero absoluto).
    """
    if series is None:
        return None
    n = min(len(series), len(x_axis))
    mask = (x_axis[:n] >= t_start) & (x_axis[:n] <= t_end)
    seg = series[:n][mask]
    seg = seg[~np.isnan(seg)]
    if len(seg) == 0:
        return None
    seg_local = seg - np.mean(seg)
    return float(np.sqrt(np.mean(seg_local ** 2)))


def compute_path_length(series: np.ndarray | None, x_axis: np.ndarray,
                        t_start: float, t_end: float) -> float | None:
    """
    Comprimento total do caminho percorrido por 'series' (soma das variações
    absolutas amostra a amostra) dentro de uma janela — um sinal que faz
    'ziguezague' tem caminho bem maior que seu deslocamento líquido
    (max-min), o que indica menos estabilidade.
    """
    if series is None:
        return None
    n = min(len(series), len(x_axis))
    mask = (x_axis[:n] >= t_start) & (x_axis[:n] <= t_end)
    seg = series[:n][mask]
    seg = seg[~np.isnan(seg)]
    if len(seg) < 2:
        return None
    return float(np.sum(np.abs(np.diff(seg))))



def normalize_trial_curve(series: np.ndarray | None, x_axis: np.ndarray,
                          t_start: float, t_end: float, n_points: int = 101) -> np.ndarray | None:
    """
    Recorta 'series' na janela [t_start, t_end] e reamostra pra uma escala
    de tempo normalizada de 0% a 100% (n_points pontos), independente da
    duração real do trecho — permite sobrepor vários trials de durações
    diferentes no mesmo eixo (0-100% do movimento).
    """
    if series is None:
        return None
    n = min(len(series), len(x_axis))
    mask = (x_axis[:n] >= t_start) & (x_axis[:n] <= t_end)
    x_w = x_axis[:n][mask]
    y_w = series[:n][mask]
    valid = ~np.isnan(y_w)
    if np.sum(valid) < 3:
        return None
    x_w, y_w = x_w[valid], y_w[valid]
    if x_w[-1] <= x_w[0]:
        return None
    x_pct = (x_w - x_w[0]) / (x_w[-1] - x_w[0]) * 100.0
    x_target = np.linspace(0, 100, n_points)
    return np.interp(x_target, x_pct, y_w)


def gyro_relative_velocity(thigh_gyro: pd.DataFrame | None, shank_gyro: pd.DataFrame | None,
                           fs: float, axis: str = "Z", sign: float = -1.0) -> np.ndarray | None:
    """
    Velocidade angular relativa entre dois segmentos (ex.: perna − coxa),
    BRUTA (num eixo cru do celular, não mapeado por papel AP/ML/Vertical),
    já com o bias removido (mediana do primeiro segundo) — sem integrar.
    Usada tanto pra estimar o ângulo (integrando depois) quanto pra
    sincronizar contra a velocidade angular da cinemática.
    """
    if thigh_gyro is None or shank_gyro is None:
        return None
    if axis not in thigh_gyro.columns or axis not in shank_gyro.columns:
        return None
    g_thigh = try_numeric(thigh_gyro[axis]).values.astype(float)
    g_shank = try_numeric(shank_gyro[axis]).values.astype(float)
    n = min(len(g_thigh), len(g_shank))
    if n < 2:
        return None
    gyro_rel = g_shank[:n] - g_thigh[:n]
    bias_n = max(1, min(n, int(fs)))
    bias = float(np.median(gyro_rel[:bias_n]))
    gyro_rel = gyro_rel - bias
    return sign * gyro_rel


def angular_velocity_from_angle(angle: np.ndarray | None, x_axis: np.ndarray) -> np.ndarray | None:
    """Velocidade angular (°/s) por derivação numérica do ângulo — pra comparar/sincronizar com a velocidade angular bruta do giroscópio."""
    if angle is None:
        return None
    n = min(len(angle), len(x_axis))
    if n < 2:
        return None
    return np.gradient(angle[:n], x_axis[:n])


def estimate_gyro_lag(kinem_velocity: np.ndarray | None, gyro_velocity: np.ndarray | None,
                      x_axis: np.ndarray, t_start: float, t_end: float,
                      max_lag: float = 3.0, lag_step: float = 0.01,
                      min_corr: float | None = 0.5) -> tuple:
    """
    Acha o atraso (segundos) que maximiza a correlação entre a velocidade
    angular da cinemática (kinem_velocity, já derivada) e a velocidade
    angular relativa BRUTA do giroscópio (gyro_velocity, mesma grade de
    tempo x_axis) — testando uma faixa de atrasos de -max_lag a +max_lag,
    em passos de lag_step. Só usa a janela [t_start, t_end] (tipicamente a
    janela de calibração) pra achar o atraso — evita "forçar" a
    concordância usando os ciclos de teste.

    Positivo = giroscópio precisa ser adiantado nesse tanto pra alinhar
    (equivalente a: o celular estava atrasado em relação à cinemática).

    min_corr: correlação mínima pra aceitar o atraso encontrado (padrão
    0.5). Sem essa trava, a função sempre devolve o MELHOR atraso
    encontrado na busca, mesmo quando essa "melhor" correlação é fraca
    (ex.: r=0.15, quase ruído) — nesse caso o atraso devolvido não
    significa sincronização de verdade, só o pico mais alto entre opções
    todas ruins, e aplicá-lo pode piorar a integração em vez de ajudar
    (visto na prática: um lag mal estimado deslocou a janela de
    calibração o suficiente pra integração nunca atingir o ângulo
    verdadeiro). Com a trava, se a melhor correlação não passar de
    min_corr, retorna (None, melhor_correlacao_mesmo_assim) — o None
    sinaliza pro chamador não aplicar nenhum deslocamento extra, mas a
    correlação ainda vem no retorno pra exibir o motivo na tela. Passe
    None pra desligar a trava e manter o comportamento antigo.

    Retorna (melhor_atraso, melhor_correlacao), ou (None, None) se não
    der pra calcular (dados insuficientes na janela), ou (None,
    melhor_correlacao) se a trava de min_corr rejeitar o resultado.
    """
    if kinem_velocity is None or gyro_velocity is None:
        return None, None
    n = min(len(kinem_velocity), len(gyro_velocity), len(x_axis))
    x = x_axis[:n]
    kv = kinem_velocity[:n]
    gv = gyro_velocity[:n]
    mask = (x >= t_start) & (x <= t_end)
    if np.sum(mask) < 10:
        return None, None

    melhor_corr = -np.inf
    melhor_atraso = None
    for atraso in np.arange(-max_lag, max_lag + lag_step, lag_step):
        gv_shifted = np.interp(x + atraso, x, gv, left=np.nan, right=np.nan)
        seg_k = kv[mask]
        seg_g = gv_shifted[mask]
        valid = ~np.isnan(seg_k) & ~np.isnan(seg_g)
        if np.sum(valid) < 10:
            continue
        std_k, std_g = np.std(seg_k[valid]), np.std(seg_g[valid])
        if std_k == 0 or std_g == 0:
            continue
        corr = float(np.corrcoef(seg_k[valid], seg_g[valid])[0, 1])
        if np.isfinite(corr) and corr > melhor_corr:
            melhor_corr = corr
            melhor_atraso = float(atraso)
    if melhor_atraso is None:
        return None, None
    if min_corr is not None and melhor_corr < min_corr:
        return None, melhor_corr
    return melhor_atraso, melhor_corr


def apply_lag_to_series(series: np.ndarray | None, x_axis: np.ndarray, atraso: float | None) -> np.ndarray | None:
    """Desloca 'series' no tempo por 'atraso' segundos (interpolando na mesma grade x_axis) — usa o atraso encontrado por estimate_gyro_lag."""
    if series is None or atraso is None:
        return series
    n = min(len(series), len(x_axis))
    x = x_axis[:n]
    return np.interp(x + atraso, x, series[:n], left=np.nan, right=np.nan)


def linear_detrend_between(series: np.ndarray | None, x_axis: np.ndarray,
                           t_start_ref: float, t_end_ref: float,
                           ref_window: float = 1.0) -> np.ndarray | None:
    """
    Corrige uma deriva aproximadamente linear (comum em ângulo obtido por
    integração pura de giroscópio, sem acelerômetro) — subtrai uma reta
    que vale a média de 'series' perto de t_start_ref no início e a média
    perto de t_end_ref no fim, forçando os dois pontos de volta perto de
    zero (a deriva costuma se acumular de forma aproximadamente constante
    ao longo do tempo, então uma correção linear resolve a maior parte).

    Só corrige DEPOIS de t_start_ref (antes disso, a série permanece
    inalterada) — não mexe no trecho de calibração, só no de teste.
    """
    if series is None:
        return None
    n = min(len(series), len(x_axis))
    x = x_axis[:n]
    y = series[:n].copy()
    v_start = compute_mean(y, x, t_start_ref, t_start_ref + ref_window)
    v_end = compute_mean(y, x, t_end_ref - ref_window, t_end_ref)
    if v_start is None or v_end is None:
        return series
    t_mid_start = t_start_ref + ref_window / 2
    t_mid_end = t_end_ref - ref_window / 2
    if t_mid_end <= t_mid_start:
        return series
    mask = x >= t_start_ref
    frac = (x[mask] - t_mid_start) / (t_mid_end - t_mid_start)
    tendencia = v_start + frac * (v_end - v_start)
    y[mask] = y[mask] - tendencia
    return y


def recalibrate_by_checkpoints(series: np.ndarray | None, x_axis: np.ndarray,
                               checkpoints: list, target_value: float = 0.0,
                               win: float = 0.4, min_checkpoints: int = 2) -> tuple:
    """
    Corrige deriva residual de um ângulo obtido por integração pura de
    giroscópio usando vários pontos de referência ao longo da gravação,
    não só dois — tipicamente os instantes em que a pessoa está parada,
    em pé, ENTRE uma repetição e outra (que deveriam fisicamente voltar
    pra perto de 'target_value', já que é a mesma postura toda vez).

    Diferente de linear_detrend_between (uma reta única do início ao
    fim), aqui o "erro" medido em cada checkpoint é interpolado
    LINEARMENTE PONTO A PONTO (uma linha poligonal, não uma reta só) e
    subtraído do sinal — resetando o drift a cada ciclo em vez de deixar
    acumular a gravação inteira. Fora do primeiro/último checkpoint, o
    erro é mantido constante (igual ao checkpoint mais próximo), não
    extrapolado.

    checkpoints: lista de instantes (s) a usar como âncora de zero —
    tipicamente as bordas entre trials (detect_trial_windows), ou os
    pontos médios entre o fim de uma repetição e o início da próxima.
    win: meia-largura (s) da janela em torno de cada checkpoint usada
    pra medir o valor bruto ali (igual ref_window de linear_detrend_between).
    min_checkpoints: mínimo de checkpoints com dado válido pra aplicar a
    correção — com menos que isso, não há informação suficiente pra uma
    correção ponto-a-ponto (cai pra devolver a série sem mudar).

    Retorna (serie_corrigida, lista_de_(tempo,erro_medido)_usados) — o
    segundo item é só pra exibir/depurar; se não der pra corrigir,
    retorna a série original e lista vazia.
    """
    if series is None or not checkpoints:
        return series, []
    n = min(len(series), len(x_axis))
    x = x_axis[:n]
    y = series[:n].copy()

    pontos = []
    for cp in sorted(checkpoints):
        erro = compute_mean(y, x, cp - win, cp + win)
        if erro is not None:
            pontos.append((float(cp), float(erro) - target_value))

    if len(pontos) < min_checkpoints:
        return series, pontos

    tempos_cp = np.array([p[0] for p in pontos])
    erros_cp = np.array([p[1] for p in pontos])
    # np.interp já mantém constante fora da faixa (sem extrapolar) por padrão.
    tendencia = np.interp(x, tempos_cp, erros_cp)
    y_corrigida = y - tendencia
    return y_corrigida, pontos


def knee_angle_gyro_relative_integration(thigh_gyro: pd.DataFrame | None, shank_gyro: pd.DataFrame | None,
                                         fs: float, axis: str = "Z", lowpass_hz: float | None = 5.0,
                                         sign: float = -1.0, x_axis: np.ndarray | None = None,
                                         lag_seconds: float | None = None) -> np.ndarray | None:
    """
    Ângulo (BRUTO, não calibrado) por integração DIRETA da velocidade
    angular relativa entre dois segmentos (ex.: perna − coxa), num eixo
    bruto do celular (não mapeado por papel AP/ML/Vertical — usa a coluna
    do jeito que veio do sensor). Diferente do filtro complementar (que
    funde giroscópio + acelerômetro em CADA segmento separadamente antes
    de subtrair), aqui a diferença é calculada ANTES de integrar — na
    prática isso tende a cancelar uma parte do erro/deriva comum aos dois
    sensores (testado com dados reais: seguiu a forma do Kinem bem melhor
    que o filtro complementar nessa gravação).

    Sem acelerômetro nenhum — não corrige deriva de longo prazo; precisa
    de calibração (ex.: calibrate_two_point) pra virar um ângulo com
    escala real, e tende a "andar" (drift) em gravações muito longas.

    axis: qual coluna bruta (X/Y/Z) do giroscópio usar — depende de como o
    celular foi montado; teste qual eixo acompanha melhor o movimento
    esperado (comparando visualmente com o Kinem).
    sign: +1 ou -1, ajusta o sentido do ângulo resultante.
    x_axis, lag_seconds: se os dois forem informados, desloca a
    velocidade angular relativa por lag_seconds (ex.: achado por
    estimate_gyro_lag) antes de integrar — refina a sincronização
    especificamente pra esse cálculo.
    """
    gyro_rel = gyro_relative_velocity(thigh_gyro, shank_gyro, fs, axis=axis, sign=sign)
    if gyro_rel is None:
        return None
    if x_axis is not None and lag_seconds is not None:
        gyro_rel = apply_lag_to_series(gyro_rel, x_axis, lag_seconds)
    angle = np.degrees(np.nancumsum(np.nan_to_num(gyro_rel)) / fs)
    if lowpass_hz:
        angle = lowpass_array(angle, fs, lowpass_hz)
    return angle


def calibrate_two_point(series: np.ndarray | None, x_axis: np.ndarray,
                        t0_start: float, t0_end: float, t1_start: float, t1_end: float,
                        val0: float = 0.0, val1: float = 90.0,
                        auto_sign: bool = True) -> tuple:
    """
    Transformação linear de 2 pontos: a média de 'series' na janela
    [t0_start,t0_end] passa a valer val0, e a média em [t1_start,t1_end]
    passa a valer val1 — corrige viés E ganho juntos (ao contrário de um
    offset simples, que só corrige viés).

    auto_sign: se True (padrão), detecta quando o sinal bruto se move na
    direção OPOSTA à esperada (ex.: v1 sai negativo quando val1 é
    positivo — comum quando o celular foi montado em orientação diferente
    de um participante pro outro) e reflete a série em torno de v0 antes
    de calibrar. Sem isso, o ganho calculado sairia negativo e inverteria
    o sinal da curva INTEIRA (inclusive deriva/drift fora da janela de
    calibração, amplificando erros em vez de só corrigir a escala). Com a
    correção, o ganho final fica sempre positivo (mesma direção
    anatômica esperada), só a magnitude muda conforme os dados.

    Retorna (serie_calibrada, valor_bruto_ponto0, valor_bruto_ponto1,
    sinal_foi_invertido) — os dois do meio são só pra exibir na tela; se
    não der pra calibrar (dados insuficientes ou os dois pontos iguais),
    retorna a série sem mudar e (None, None, False).
    """
    v0 = compute_mean(series, x_axis, t0_start, t0_end)
    v1 = compute_mean(series, x_axis, t1_start, t1_end)
    if v0 is None or v1 is None or v1 == v0:
        return series, v0, v1, False

    sinal_invertido = False
    serie_usada = series
    v1_usado = v1
    if auto_sign and val1 != val0:
        sinal_esperado = np.sign(val1 - val0)
        sinal_real = np.sign(v1 - v0)
        if sinal_real != 0 and sinal_real != sinal_esperado:
            # Reflete a série em torno de v0 — inverte a direção do
            # movimento bruto, preservando a magnitude, sem deixar o
            # ganho ficar negativo (que inverteria tudo, não só a escala).
            serie_usada = 2 * v0 - series
            v1_usado = 2 * v0 - v1
            sinal_invertido = True

    ganho = (val1 - val0) / (v1_usado - v0)
    calibrado = (serie_usada - v0) * ganho + val0
    return calibrado, v0, v1, sinal_invertido


def knee_angle_frontal_functional(vetor_coxa: np.ndarray, vetor_perna: np.ndarray, x_axis: np.ndarray,
                                  t_neutral_start: float, t_neutral_end: float,
                                  t_calib_start: float, t_calib_end: float,
                                  normalize_valgus_sign: bool = True) -> tuple:
    """
    Ângulo frontal do joelho (Kinem) com correção de "cross-talk" por
    calibração funcional: em vez de assumir que o eixo X bruto do Kinem já
    é exatamente o eixo mediolateral anatômico (o que raramente é
    verdade — o corpo nunca fica perfeitamente alinhado com os eixos da
    câmera), acha o plano sagital FUNCIONAL de verdade por PCA na
    variação horizontal (X,Y) dos vetores de coxa/perna durante um
    movimento de calibração conhecido (ex.: a flexão até o platô), e
    projeta o ângulo frontal na direção perpendicular a esse plano — a
    direção mediolateral REAL, não a assumida.

    vetor_coxa, vetor_perna: arrays (N,3) — tipicamente
    (quadril − joelho) e (tornozelo − joelho), na mesma convenção de
    eixos do Kinem (X,Y horizontais, Z vertical).
    t_neutral_*: janela parada, em pé (referência de zero).
    t_calib_*: janela do movimento usado pra achar o plano funcional
    (precisa ter uma variação de flexão clara — ex.: do início da
    gravação até o platô/pico).

    normalize_valgus_sign: a direção mediolateral vem de um PCA/SVD, cujo
    sinal é matematicamente ARBITRÁRIO (a mesma "linha" pode sair
    orientada pra qualquer lado) — isso significa que o resultado pode
    sair com o sinal invertido (valgo lido como positivo, ou vice-versa),
    sem nenhum erro na lógica do cálculo. Quando True (padrão), assume a
    convenção clínica mais comum pra esse tipo de teste — valgo dinâmico
    (negativo) predominando sobre varo durante os ciclos de teste (depois
    de t_calib_end) — e inverte o sinal se a maior excursão observada ali
    for positiva. É uma SUPOSIÇÃO sobre o padrão esperado, não uma certeza
    — se a pessoa realmente fizer varo em vez de valgo, essa normalização
    vai inverter errado; desligue (False) se isso for um problema.

    Retorna (angulo_frontal_corrigido, rotacao_funcional_graus,
    variancia_explicada) — os 2 últimos são só informativos (quanto o
    eixo "verdadeiro" está girado em relação ao eixo bruto da câmera, e
    quão bem definida ficou essa direção).
    """
    norm_c = np.linalg.norm(vetor_coxa, axis=1, keepdims=True)
    norm_p = np.linalg.norm(vetor_perna, axis=1, keepdims=True)
    norm_c[norm_c == 0] = np.nan
    norm_p[norm_p == 0] = np.nan
    vc = vetor_coxa / norm_c
    vp = vetor_perna / norm_p

    n = min(len(vc), len(vp), len(x_axis))
    vc, vp = vc[:n], vp[:n]
    x = x_axis[:n]
    mask_neutra = (x >= t_neutral_start) & (x <= t_neutral_end)
    mask_calib = (x >= t_calib_start) & (x <= t_calib_end)
    if np.sum(mask_neutra) < 3 or np.sum(mask_calib) < 10:
        return None, None, None

    coxa_inicial = np.nanmean(vc[mask_neutra], axis=0)
    perna_inicial = np.nanmean(vp[mask_neutra], axis=0)
    mudanca_coxa = vc - coxa_inicial
    mudanca_perna = vp - perna_inicial

    mudancas_h = np.vstack([mudanca_coxa[mask_calib, :2], mudanca_perna[mask_calib, :2]])
    valid_h = ~np.any(np.isnan(mudancas_h), axis=1)
    mudancas_h = mudancas_h[valid_h]
    if len(mudancas_h) < 10:
        return None, None, None
    mudancas_h = mudancas_h - np.nanmean(mudancas_h, axis=0)
    try:
        _, sv, vt = np.linalg.svd(mudancas_h, full_matrices=False)
    except np.linalg.LinAlgError:
        return None, None, None
    direcao_sagital_xy = vt[0]
    direcao_ml_xy = np.array([-direcao_sagital_xy[1], direcao_sagital_xy[0]])
    rotacao_graus = float(np.degrees(np.arctan2(direcao_sagital_xy[1], direcao_sagital_xy[0])))
    variancia = float(sv[0] ** 2 / np.sum(sv ** 2)) if np.sum(sv ** 2) > 0 else None

    coxa_ml = vc[:, :2] @ direcao_ml_xy
    perna_ml = vp[:, :2] @ direcao_ml_xy
    inc_coxa = np.unwrap(np.arctan2(coxa_ml, vc[:, 2]))
    inc_perna = np.unwrap(np.arctan2(perna_ml, vp[:, 2]))
    angulo = np.degrees(inc_perna - inc_coxa)
    baseline = np.nanmean(angulo[mask_neutra])
    if np.isfinite(baseline):
        angulo = angulo - baseline

    if normalize_valgus_sign:
        mask_pos_calib = x >= t_calib_end
        if np.sum(mask_pos_calib) > 10:
            seg = angulo[mask_pos_calib]
            seg_valid = seg[~np.isnan(seg)]
            if len(seg_valid) > 0:
                p_baixo, p_alto = np.nanpercentile(seg_valid, [2, 98])
                if abs(p_alto) > abs(p_baixo):
                    angulo = -angulo

    return angulo, rotacao_graus, variancia


def compute_auc_abs(series: np.ndarray | None, x_axis: np.ndarray,
                    t_start: float, t_end: float) -> float | None:
    """
    Integral de |série| (área sob a curva do valor absoluto) dentro de uma
    janela — representa a "exposição acumulada" ao desvio (ex.: quanto
    tempo x quanta inclinação, não só o pico) — dois trials com o mesmo
    pico podem ter exposição bem diferente se um ficou lá mais tempo.
    """
    if series is None:
        return None
    n = min(len(series), len(x_axis))
    mask = (x_axis[:n] >= t_start) & (x_axis[:n] <= t_end)
    x_w = x_axis[:n][mask]
    y_w = np.abs(series[:n][mask])
    valid = ~np.isnan(y_w)
    if np.sum(valid) < 2:
        return None
    return float(np.trapezoid(y_w[valid], x_w[valid]))


def resultant_magnitude(*components: np.ndarray | None) -> np.ndarray | None:
    """sqrt(soma dos quadrados) dos componentes informados — combina eixos (ex.: velocidade angular resultante AP+ML+V) num único sinal de magnitude."""
    validos = [c for c in components if c is not None]
    if not validos:
        return None
    n = min(len(c) for c in validos)
    soma_quad = np.zeros(n)
    for c in validos:
        soma_quad += c[:n] ** 2
    return np.sqrt(soma_quad)


def compute_jerk_rms(series: np.ndarray | None, x_axis: np.ndarray,
                     t_start: float, t_end: float, lowpass_hz: float | None = 5.0,
                     fs: float | None = None) -> float | None:
    """
    Deriva 'series' (já uma velocidade, ex.: velocidade angular ou linear)
    mais uma vez pra obter o jerk, filtra (passa-baixa, evita amplificar
    ruído da derivação) e calcula o RMS dentro da janela — quanto menor,
    mais suave/controlado o movimento.
    """
    if series is None:
        return None
    jerk = compute_derivative(series, x_axis)
    if jerk is None:
        return None
    if lowpass_hz:
        fs_local = fs if fs else 1.0 / np.median(np.diff(x_axis[:len(jerk)]))
        jerk = lowpass_array(jerk, fs_local, lowpass_hz)
    return compute_rms(jerk, x_axis, t_start, t_end)


def compute_jerk_normalized(series: np.ndarray | None, x_axis: np.ndarray,
                            t_start: float, t_end: float, lowpass_hz: float | None = 5.0,
                            fs: float | None = None) -> float | None:
    """
    Jerk RMS normalizado pela duração e pela amplitude do trecho — permite
    comparar suavidade entre trials/pessoas com durações e amplitudes
    diferentes (um jerk RMS bruto maior pode só refletir um movimento mais
    rápido ou maior, não necessariamente menos suave).
    """
    jerk_rms = compute_jerk_rms(series, x_axis, t_start, t_end, lowpass_hz, fs)
    if jerk_rms is None:
        return None
    duracao = t_end - t_start
    amplitude = compute_rom(series, x_axis, t_start, t_end)
    if not duracao or not amplitude:
        return None
    return float(jerk_rms * (duracao ** 3) / amplitude) if amplitude else None


def compute_stabilization_time(series: np.ndarray | None, x_axis: np.ndarray,
                               t_baseline_start: float, t_baseline_end: float,
                               t_search_start: float, t_search_end: float,
                               n_sd: float = 3.0, sustain_seconds: float = 0.5) -> float | None:
    """
    Tempo (s, a partir de t_search_start) até 'series' voltar pra dentro de
    [média_basal − n_sd·DP_basal, média_basal + n_sd·DP_basal] e permanecer
    lá por pelo menos sustain_seconds — mede quanto tempo o tronco leva pra
    "assentar" de volta perto do repouso depois da subida.

    Retorna None se não achar estabilização dentro da janela de busca.
    """
    if series is None:
        return None
    n = min(len(series), len(x_axis))
    x = x_axis[:n]
    y = series[:n]
    mask_base = (x >= t_baseline_start) & (x <= t_baseline_end)
    base_vals = y[mask_base]
    base_vals = base_vals[~np.isnan(base_vals)]
    if len(base_vals) < 3:
        return None
    media_basal = float(np.mean(base_vals))
    dp_basal = float(np.std(base_vals))
    limite = n_sd * dp_basal if dp_basal > 0 else 1e-6

    mask_busca = (x >= t_search_start) & (x <= t_search_end)
    x_b = x[mask_busca]
    y_b = y[mask_busca]
    if len(x_b) < 2:
        return None
    fs_local = 1.0 / np.median(np.diff(x_b))
    sustain_samples = max(1, int(sustain_seconds * fs_local))

    dentro = np.abs(y_b - media_basal) <= limite
    for i in range(len(dentro) - sustain_samples):
        janela = dentro[i:i + sustain_samples]
        if np.all(janela[~np.isnan(y_b[i:i + sustain_samples])]) and np.sum(~np.isnan(y_b[i:i + sustain_samples])) > 0:
            return float(x_b[i] - t_search_start)
    return None


def compute_relative_coordination(series_a: np.ndarray | None, series_b: np.ndarray | None,
                                  x_axis: np.ndarray, t_start: float, t_end: float,
                                  max_lag: float = 1.0, lag_step: float = 0.01) -> dict:
    """
    Métricas de coordenação entre dois segmentos (ex.: tronco e coxa):
    correlação (na defasagem que maximiza r) e o atraso encontrado — 'a'
    tipicamente o tronco/lombar, 'b' a coxa. Retorna um dict com
    'correlacao' e 'atraso_s' (None em qualquer um se não der pra calcular).
    """
    if series_a is None or series_b is None:
        return {"correlacao": None, "atraso_s": None}
    n = min(len(series_a), len(series_b), len(x_axis))
    x = x_axis[:n]
    a = series_a[:n]
    b = series_b[:n]
    mask = (x >= t_start) & (x <= t_end)
    if np.sum(mask) < 10:
        return {"correlacao": None, "atraso_s": None}

    melhor_corr, melhor_atraso = -np.inf, None
    for atraso in np.arange(-max_lag, max_lag + lag_step, lag_step):
        b_deslocado = np.interp(x + atraso, x, b, left=np.nan, right=np.nan)
        seg_a, seg_b = a[mask], b_deslocado[mask]
        valid = ~np.isnan(seg_a) & ~np.isnan(seg_b)
        if np.sum(valid) < 10:
            continue
        std_a, std_b = np.std(seg_a[valid]), np.std(seg_b[valid])
        if std_a == 0 or std_b == 0:
            continue
        corr = float(np.corrcoef(seg_a[valid], seg_b[valid])[0, 1])
        if np.isfinite(corr) and corr > melhor_corr:
            melhor_corr, melhor_atraso = corr, float(atraso)
    if melhor_atraso is None:
        return {"correlacao": None, "atraso_s": None}
    return {"correlacao": melhor_corr, "atraso_s": melhor_atraso}


def anatomical_functional_calibration(acc: np.ndarray, gyr: np.ndarray,
                                      quiet_mask: np.ndarray,
                                      active_percentile: float = 55.0) -> np.ndarray:
    """
    Acha os eixos anatômicos (AP, Vertical, ML) de um sensor, EXPRESSOS NAS
    COORDENADAS BRUTAS DO SENSOR — corrige uma montagem qualquer (o celular
    pode estar preso em qualquer orientação), sem precisar saber de
    antemão qual eixo bruto (X/Y/Z) corresponde a qual direção anatômica.

    1. Vertical: mediana do acelerômetro num trecho parado (quiet_mask),
       normalizada — assume que ali a única aceleração relevante é a
       gravidade.
    2. Eixo de flexão (ML): remove do giroscópio a componente paralela à
       vertical (rotação em torno do eixo vertical não é flexão/lateral),
       e acha por PCA/SVD a direção dominante de rotação nos trechos de
       MAIOR movimento (top (100-active_percentile)% de |giroscópio|
       horizontal) — a ideia é que o movimento do teste é dominado por um
       eixo de flexão bem definido, e a SVD encontra essa direção sem
       precisar de suposição prévia sobre a montagem.
    3. AP: produto vetorial vertical×ML, reortogonalizando ML em seguida
       (garante um sistema ortogonal mesmo com pequenos erros numéricos).

    Retorna uma matriz 3×3 cujas COLUNAS são os vetores AP, Vertical, ML
    (nessa ordem), expressos nas coordenadas brutas X/Y/Z do sensor.

    Atenção: o sinal do eixo ML (e portanto do AP) sai de um SVD — é
    matematicamente ARBITRÁRIO (pode sair invertido sem nenhum erro).
    Resolva comparando com outro sensor de referência (ver
    resolve_axis_sign_ambiguity) antes de usar pra comparar dois sensores.
    """
    vertical = np.median(acc[quiet_mask], axis=0)
    vertical = vertical / np.linalg.norm(vertical)

    gh = gyr - np.outer(gyr @ vertical, vertical)
    mag_gh = np.linalg.norm(gh, axis=1)
    # Linhas com NaN/Inf (comuns nas bordas depois de alinhar/deslocar os
    # sinais no tempo) precisam ser excluídas ANTES do percentil e da SVD —
    # um NaN sozinho corrompe o limiar (vira NaN, a comparação com NaN dá
    # sempre False, cai no "sem amostras ativas" e acaba incluindo as
    # próprias linhas com NaN na SVD, que aí não converge).
    valido = np.isfinite(mag_gh) & np.all(np.isfinite(gh), axis=1)
    if np.sum(valido) < 10:
        raise ValueError("Dados insuficientes (sem NaN/Inf) para calibração funcional dos eixos.")
    gh_valido = gh[valido]
    mag_gh_valido = mag_gh[valido]
    limiar = np.percentile(mag_gh_valido, active_percentile)
    ativo = mag_gh_valido > limiar
    if np.sum(ativo) < 10:
        ativo = np.ones(len(gh_valido), dtype=bool)

    _, _, vh = np.linalg.svd(gh_valido[ativo], full_matrices=False)
    ml = vh[0]
    ml = ml - np.dot(ml, vertical) * vertical
    ml = ml / np.linalg.norm(ml)
    ap = np.cross(vertical, ml)
    ap = ap / np.linalg.norm(ap)
    ml = np.cross(ap, vertical)
    ml = ml / np.linalg.norm(ml)
    return np.column_stack([ap, vertical, ml])


def resolve_axis_sign_ambiguity(gyr_a: np.ndarray, basis_a: np.ndarray,
                                gyr_b: np.ndarray, basis_b: np.ndarray) -> np.ndarray:
    """
    Corrige a ambiguidade de sinal do eixo funcional (ML/AP) de
    anatomical_functional_calibration comparando dois sensores que deveriam
    se mover de forma correlacionada (ex.: tronco e coxa, ambos flexionando
    junto) — inverte os eixos de 'basis_b' se a correlação der negativa,
    pra deixar os dois na mesma convenção. Retorna basis_b (ajustada).
    """
    vel_a_ml = gyr_a @ basis_a[:, 2]
    vel_b_ml = gyr_b @ basis_b[:, 2]
    if np.std(vel_a_ml) > 0 and np.std(vel_b_ml) > 0:
        if np.corrcoef(vel_a_ml, vel_b_ml)[0, 1] < 0:
            basis_b = basis_b.copy()
            basis_b[:, [0, 2]] *= -1  # inverte AP e ML (mantém Vertical)
    return basis_b


def fuse_orientation_series(acc: np.ndarray, gyr: np.ndarray, basis: np.ndarray,
                            fs: float, kp: float = 1.2) -> "_Rotation":
    """
    Estima a orientação de um sensor ao longo do tempo por fusão
    giroscópio+acelerômetro (integra o giroscópio pra acompanhar a
    rotação rápida, corrige progressivamente com o acelerômetro pra não
    "derivar" no longo prazo — igual um filtro complementar, mas em 3D
    completo com matrizes de rotação, não só um ângulo isolado).

    A confiança no acelerômetro cai quando sua magnitude foge de ~9,81
    m/s² (ou seja, quando há aceleração dinâmica de verdade, não só
    gravidade) — evita que uma freada/impacto seja interpretado como
    mudança de inclinação.

    basis: matriz 3×3 de anatomical_functional_calibration (AP/Vertical/ML
    em coordenadas do sensor) — usada só como referência inicial de
    orientação (assume que o corpo começa alinhado com o mundo).

    Retorna um objeto scipy Rotation (um por amostra) representando a
    orientação do sensor em relação ao referencial do mundo/anatômico.
    """
    R = _Rotation.from_matrix(basis.T)
    n = len(acc)
    out = np.empty((n, 3, 3))
    world_g = np.array([0.0, 1.0, 0.0])
    for i in range(n):
        norma_acc = np.linalg.norm(acc[i])
        av = acc[i] / (norma_acc + 1e-12)
        pred = R.inv().apply(world_g)
        confianca = np.exp(-((norma_acc - 9.81) / 1.5) ** 2)
        omega = gyr[i] + kp * confianca * np.cross(av, pred)
        if i:
            R = R * _Rotation.from_rotvec(omega / fs)
        out[i] = R.as_matrix()
    return _Rotation.from_matrix(out)


def trunk_thigh_fused_angles(l5_acc: np.ndarray, l5_gyr: np.ndarray,
                             coxa_acc: np.ndarray, coxa_gyr: np.ndarray,
                             fs: float, quiet_mask: np.ndarray,
                             lowpass_hz: float | None = 2.5,
                             kp: float = 1.2) -> dict:
    """
    Pipeline completo de fusão de orientação 3D pro tronco (L5) e a coxa:
    calibração funcional dos eixos (anatomical_functional_calibration),
    correção de ambiguidade de sinal entre os dois sensores, fusão
    giroscópio+acelerômetro (fuse_orientation_series), e extração dos
    ângulos absolutos do tronco e relativos tronco-coxa (flexão e
    inclinação lateral).

    l5_acc, l5_gyr, coxa_acc, coxa_gyr: arrays (N,3) — acelerômetro em
    m/s² e giroscópio em RAD/s (unidade bruta do sensor), na mesma grade
    de tempo/frequência fs.
    quiet_mask: booleano (N,) marcando um trecho parado, em pé (referência
    de vertical e de zero) — tipicamente o começo da gravação.

    Retorna dict com: 'flexao_absoluta', 'lateral_absoluta' (tronco em
    relação ao mundo/vertical), 'flexao_relativa', 'lateral_relativa'
    (tronco em relação à coxa) — todos em graus, já zerados no trecho
    'quiet_mask' e filtrados (passa-baixa) se lowpass_hz for informado.
    """
    def _preencher_nan(arr):
        # Amostras com NaN (comuns nas bordas depois de alinhar/deslocar os
        # sinais no tempo — o deslocamento "empurra" parte do sinal pra
        # fora do trecho com dado real) quebram tanto a SVD quanto a
        # integração amostra-a-amostra da fusão (um NaN "contamina" tudo
        # que vem depois). Preenche copiando o valor válido mais próximo
        # (não inventa dado novo, só repete a borda) — funciona bem porque
        # esses NaN ficam concentrados nas pontas, não no meio da gravação.
        df_tmp = pd.DataFrame(arr)
        return df_tmp.ffill().bfill().to_numpy()

    l5_acc = _preencher_nan(l5_acc)
    l5_gyr = _preencher_nan(l5_gyr)
    coxa_acc = _preencher_nan(coxa_acc)
    coxa_gyr = _preencher_nan(coxa_gyr)

    basis_l5 = anatomical_functional_calibration(l5_acc, l5_gyr, quiet_mask)
    basis_coxa = anatomical_functional_calibration(coxa_acc, coxa_gyr, quiet_mask)
    basis_coxa = resolve_axis_sign_ambiguity(l5_gyr, basis_l5, coxa_gyr, basis_coxa)

    r_l5 = fuse_orientation_series(l5_acc, l5_gyr, basis_l5, fs, kp=kp)
    r_coxa = fuse_orientation_series(coxa_acc, coxa_gyr, basis_coxa, fs, kp=kp)

    r_l5_anat = r_l5 * _Rotation.from_matrix(basis_l5)
    r_coxa_anat = r_coxa * _Rotation.from_matrix(basis_coxa)
    r_rel = r_coxa_anat.inv() * r_l5_anat

    e_abs = r_l5_anat.as_euler("xyz", degrees=True)
    e_rel = r_rel.as_euler("xyz", degrees=True)

    def _finish(x):
        x_rad_unwrap = np.unwrap(np.deg2rad(x))
        x_deg = np.degrees(x_rad_unwrap)
        baseline = np.nanmedian(x_deg[quiet_mask])
        x_deg = x_deg - baseline
        if lowpass_hz:
            x_deg = lowpass_array(x_deg, fs, lowpass_hz)
        return x_deg

    return {
        "flexao_absoluta": _finish(e_abs[:, 2]),
        "lateral_absoluta": _finish(e_abs[:, 0]),
        "flexao_relativa": _finish(e_rel[:, 2]),
        "lateral_relativa": _finish(e_rel[:, 0]),
        "flexao_absoluta_coxa": _finish(r_coxa_anat.as_euler("xyz", degrees=True)[:, 2]),
        "lateral_absoluta_coxa": _finish(r_coxa_anat.as_euler("xyz", degrees=True)[:, 0]),
    }


def compute_duration_near_peak(series: np.ndarray | None, x_axis: np.ndarray,
                               t_start: float, t_end: float, frac: float = 0.95) -> float | None:
    """
    Tempo (s) em que 'series' permanece acima de frac×pico dentro da
    janela — usado pra "duração da posição inferior" (quanto tempo o
    ângulo fica perto do pico de flexão, não só o instante exato do pico).
    """
    if series is None:
        return None
    n = min(len(series), len(x_axis))
    x = x_axis[:n]
    mask = (x >= t_start) & (x <= t_end)
    y = series[:n][mask]
    x_w = x[mask]
    valid = ~np.isnan(y)
    if np.sum(valid) < 2:
        return None
    pico = np.max(y[valid])
    limiar = frac * pico
    acima = y >= limiar
    acima[~valid] = False
    if not np.any(acima):
        return 0.0
    idx = np.where(acima)[0]
    return float(x_w[idx[-1]] - x_w[idx[0]])


def compute_cv_across_trials(valores: list) -> dict:
    """
    Coeficiente de variação (%) e estatísticas entre repetições, pra uma
    lista de valores (um por trial) de uma mesma métrica — mede
    consistência entre ciclos.
    Retorna dict: media, desvio_padrao, cv_pct, diferenca_primeira_ultima,
    pior_valor (maior em módulo), minimo, maximo, tendencia_linear
    (inclinação da reta ajustada por trial, unidade/trial — ou tudo None
    se não houver dados válidos).
    """
    vals = [v for v in valores if v is not None and np.isfinite(v)]
    if len(vals) < 2:
        return {"media": None, "desvio_padrao": None, "cv_pct": None,
                "diferenca_primeira_ultima": None, "pior_valor": None,
                "minimo": None, "maximo": None, "tendencia_linear": None}
    media = float(np.mean(vals))
    dp = float(np.std(vals, ddof=1))
    cv = float(dp / media * 100) if media != 0 else None
    diff = float(vals[-1] - vals[0])
    pior = float(max(vals, key=abs))
    tendencia = None
    if len(vals) >= 3:
        indices = np.arange(len(vals))
        coef = np.polyfit(indices, vals, 1)
        tendencia = float(coef[0])
    return {"media": media, "desvio_padrao": dp, "cv_pct": cv,
            "diferenca_primeira_ultima": diff, "pior_valor": pior,
            "minimo": float(np.min(vals)), "maximo": float(np.max(vals)),
            "tendencia_linear": tendencia}


def compute_mean(series: np.ndarray | None, x_axis: np.ndarray,
                 window_start: float, window_end: float) -> float | None:
    """Média de 'series' dentro de uma janela de tempo — menos sensível a picos/ruído pontual que compute_peak, bom pra referência de calibração num trecho estável."""
    if series is None:
        return None
    n = min(len(series), len(x_axis))
    mask = (x_axis[:n] >= window_start) & (x_axis[:n] <= window_end)
    seg = series[:n][mask]
    seg = seg[~np.isnan(seg)]
    if len(seg) == 0:
        return None
    return float(np.nanmean(seg))


def compute_peak(series: np.ndarray | None, x_axis: np.ndarray,
                 window_start: float, window_end: float, signed: bool = False) -> float | None:
    """
    Valor de pico de 'series' dentro de uma janela de tempo — o máximo
    (signed=False, para ângulos sempre positivos como flexão) ou o máximo em
    magnitude absoluta, preservando o sinal original (signed=True, para
    ângulos com direção como valgo/varo — retorna o pico real, positivo ou
    negativo, não só sua magnitude).
    """
    if series is None:
        return None
    n = min(len(series), len(x_axis))
    mask = (x_axis[:n] >= window_start) & (x_axis[:n] <= window_end)
    seg = series[:n][mask]
    seg = seg[~np.isnan(seg)]
    if len(seg) == 0:
        return None
    if signed:
        idx = np.argmax(np.abs(seg))
        return float(seg[idx])
    return float(np.nanmax(seg))


def zero_reference_angle(series: np.ndarray | None, x_axis: np.ndarray,
                         baseline_start: float, baseline_end: float) -> np.ndarray | None:
    """
    Ajusta um sinal de ângulo para que a média numa janela de referência
    (em segundos relativos ao pico) vire 0° — útil pra fazer 0° = extensão
    completa (postura inicial, antes do movimento) e o resto do sinal subir
    conforme a flexão aumenta.
    """
    if series is None:
        return None
    n = min(len(series), len(x_axis))
    mask = (x_axis[:n] >= baseline_start) & (x_axis[:n] <= baseline_end)
    if not np.any(mask):
        return series
    baseline = np.nanmean(series[:n][mask])
    if np.isnan(baseline):
        return series
    return series - baseline


# ──────────────────────────────────────────────
# Exportação
# ──────────────────────────────────────────────

def build_export_sheet(aligned, kinem_ref, acc_file, gyr_file, kinem_keywords, t,
                       none_label: str = NONE_LABEL) -> pd.DataFrame:
    """Monta o DataFrame de uma aba do Excel (L5 ou Joelho): tempo + Kinem + ACC + GYR."""
    dfs = [pd.DataFrame({"Tempo (s)": t})]

    kdf = aligned.get(kinem_ref, pd.DataFrame())
    k_cols = kinem_cols_for_body(kdf, *kinem_keywords)
    if k_cols:
        dfs.append(kdf[k_cols].reset_index(drop=True))

    if acc_file and acc_file != none_label and acc_file in aligned:
        adf = aligned[acc_file]
        cols = [c for c in adf.columns if is_xyz_col(c)]
        if cols:
            dfs.append(adf[cols].add_prefix("ACC_").reset_index(drop=True))

    if gyr_file and gyr_file != none_label and gyr_file in aligned:
        gdf = aligned[gyr_file]
        cols = [c for c in gdf.columns if is_xyz_col(c)]
        if cols:
            dfs.append(gdf[cols].add_prefix("GYR_").reset_index(drop=True))

    result = pd.concat(dfs, axis=1)
    return result.iloc[:len(t)]
