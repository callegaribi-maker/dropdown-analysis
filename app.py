"""
Lateral Step-Down Test — processamento de dados (página única).

Fluxo: 1) dados brutos · 2) sincronizar e analisar · 3) registro completo ·
4) análise das repetições (joelho + L5) · 5) fases: preparo, descida e subida · 6) exportar.
Processamento em stepdown/ (método validado no estudo piloto com 8 participantes).
O app anterior continua disponível em pages/1_App_anterior.py.
"""
import hashlib
import io

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from stepdown import individual as ind
from stepdown import piloto

st.set_page_config(page_title="Lateral Step-Down test data processing", layout="wide")

_COR_PRIMARIA, _COR_DESTAQUE, _COR_ZEBRA = "#1B4B5A", "#C1541C", "#F2EFEA"
KC, CC, L5C = "#1f4e79", "#e07b00", "#555555"
COR_FASE = {"Preparo": "rgba(150,150,150,0.18)", "Descida": "rgba(31,78,121,0.16)", "Subida": "rgba(224,123,0,0.18)"}
st.markdown(f"""
<style>
    .stApp {{ font-family: "Source Sans Pro", "Helvetica Neue", sans-serif; }}
    h1 {{ color: {_COR_PRIMARIA} !important; font-weight: 700 !important;
          border-bottom: 3px solid {_COR_DESTAQUE}; padding-bottom: 0.4rem; }}
    h2, h3, h4 {{ text-transform: uppercase !important; letter-spacing: 0.09em !important;
          font-size: 1.0rem !important; font-weight: 700 !important; color: {_COR_PRIMARIA} !important;
          border-left: 4px solid {_COR_DESTAQUE}; padding-left: 0.6rem;
          margin-top: 1.8rem !important; margin-bottom: 0.6rem !important; }}
    .stButton > button[kind="primary"], .stDownloadButton > button {{
          background-color: {_COR_DESTAQUE} !important; border-color: {_COR_DESTAQUE} !important; }}
    .stButton > button[kind="primary"]:hover, .stDownloadButton > button:hover {{
          background-color: {_COR_PRIMARIA} !important; border-color: {_COR_PRIMARIA} !important; }}
    hr {{ border-color: #D9D2C7 !important; }}
</style>
""", unsafe_allow_html=True)

st.title("📊 LATERAL STEP-DOWN TEST DATA PROCESSING")

PAPEIS = {
    "kinem": "Kinem (cinemetria) — opcional",
    "coxa_acc": "Coxa — acelerômetro", "coxa_gyr": "Coxa — giroscópio",
    "perna_acc": "Perna/tornozelo — acelerômetro", "perna_gyr": "Perna/tornozelo — giroscópio",
    "l5_acc": "L5 — acelerômetro (opcional)", "l5_gyr": "L5 — giroscópio (opcional)",
}
NENHUM = "— nenhum —"
NOMES_COLUNAS = {
    "repeticao": "Repetição", "t": "Tempo do pico (s)", "usada": "Usada",
    "flex_kinem": "Pico de flexão — cinemetria (°)", "flex_cel": "Pico de flexão — celular (°)",
    "exc_kinem": "Excursão — cinemetria (°)", "exc_cel": "Excursão — celular (°)",
    "valgo_kinem": "Pico de valgo — cinemetria (°)", "valgo_cel": "Pico de valgo — celular (°)",
    "incl_perna_kinem": "Inclinação da perna — cinemetria (°)", "incl_perna_cel": "Inclinação da perna — celular (°)",
    "tronco_anterior": "Inclinação anterior do L5 (°)", "tronco_lateral": "Inclinação lateral do L5 (°)",
    "rotacao_L5": "Rotação do L5 (°)", "oscilacao_lateral": "Oscilação lateral do L5 (m/s²)",
    "fase": "Fase", "inicio_s": "Início (s)", "fim_s": "Fim (s)", "duracao_s": "Duração (s)",
    "duracao_celular_s": "Duração pelo celular (s)", "flexao_media_cel": "Flexão média — celular (°)",
    "amplitude_flexao_cel": "Amplitude de flexão — celular (°)", "amplitude_flexao_kinem": "Amplitude de flexão — cinemetria (°)",
    "velocidade_media_cel": "Velocidade média — celular (°/s)", "velocidade_pico_cel": "Velocidade de pico — celular (°/s)",
    "valgo_pico_cel": "Pico de valgo — celular (°)", "valgo_pico_kinem": "Pico de valgo — cinemetria (°)",
    "tronco_anterior_max": "Inclinação anterior do L5 (°)", "tronco_lateral_max": "Inclinação lateral do L5 (°)",
    "l5_desce_cm": "Descida do L5 — cinemetria (cm)", "l5_lateral_cm": "Deslocamento lateral do L5 — cinemetria (cm)",
    "l5_vertical_cm": "Deslocamento vertical do L5 — cinemetria (cm)",
}


def bonito(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    novas = {}
    for c in out.columns:
        base, _, sufixo = str(c).partition(" (")
        novas[c] = NOMES_COLUNAS.get(c, NOMES_COLUNAS.get(base, base) + (f" — {sufixo.rstrip(')')}" if sufixo else ""))
    return out.rename(columns=novas)


def feito(texto: str):
    """Caixa 'O que foi feito nesta etapa'."""
    st.markdown(f"<div style='background:#F2EFEA;border-left:4px solid {_COR_PRIMARIA};padding:0.6rem 0.9rem;"
                f"margin:0.2rem 0 1rem 0;font-size:0.92rem;border-radius:4px'><b>O que foi feito:</b><br>{texto}</div>",
                unsafe_allow_html=True)


def reduzir(t, *ys, n=5000):
    passo = max(1, len(t) // n)
    return (t[::passo],) + tuple(y[::passo] for y in ys)



aba_ind, aba_pil = st.tabs(["🦵 Análise individual", "📚 Estudo piloto (8 participantes)"])

# ══════════════════════════════════════════════ aba: estudo piloto
with aba_pil:
    st.header("Estudo piloto — celulares × cinemetria")
    st.markdown("8 adultos, 4 repetições cada (32 repetições). Participantes identificados como P1 a P8. "
                "Repetições escolhidas só pela cinemetria (as 4 com excursão mais próxima da mediana).")
    _df_pil = piloto.carregar()
    st.subheader("Figura dos 8 participantes")
    _fig_pil = piloto.figura(_df_pil)
    st.pyplot(_fig_pil)
    st.caption("A e D: cada ponto é uma repetição; linha tracejada = identidade (celular igual à cinemetria). "
               "B e E: diferença entre os métodos pela média dos dois; linha cheia = diferença média, tracejadas = limites com 95% das diferenças. "
               "C e F: ponto = diferença média do participante; barra = da menor à maior diferença entre as 4 repetições. "
               "Flexão do celular com o fator de escala 0,894.")
    st.subheader("Resultados")
    st.dataframe(piloto.tabela(_df_pil).round(2), hide_index=True, width="stretch")
    with st.expander("Dados por repetição (tabela da figura)"):
        st.dataframe(_df_pil, hide_index=True, width="stretch")

    st.subheader("Cálculo amostral para o estudo principal")
    feito("<b>Critério único:</b> coeficiente de correlação intraclasse (ICC) do <b>pico de valgo</b>, o desfecho com pior desempenho no piloto "
          "(a flexão precisaria de menos participantes). Teste de hipótese de Walter, Eliasziw e Donner (1998): "
          "H0 = ICC igual ao valor mínimo aceitável; H1 = ICC igual ao observado no piloto; teste unilateral; dois métodos (celular e cinemetria). "
          "O ICC do piloto é o das médias por participante, porque no estudo principal cada participante entra com a média das repetições.")
    _icc_pil = float(piloto.tabela(_df_pil).loc[1, "ICC (médias por participante)"])
    c1, c2, c3, c4, c5 = st.columns(5)
    icc_esp = c1.number_input("ICC esperado (piloto)", 0.10, 0.99, round(_icc_pil, 2), 0.01)
    icc_min = c2.number_input("ICC mínimo aceitável", 0.0, 0.95, 0.50, 0.05,
                              help="0,50 = limite inferior de 'moderado' (Koo e Li, 2016).")
    alfa = c3.number_input("Nível de significância (unilateral)", 0.01, 0.10, 0.05, 0.01)
    poder = c4.number_input("Poder", 0.70, 0.95, 0.80, 0.05)
    perdas = c5.number_input("Perdas previstas", 0.0, 0.40, 0.15, 0.05, help="Arquivos que não sincronizam, saltos de marcador, desistência.")
    if icc_esp <= icc_min:
        st.error("O ICC esperado precisa ser maior que o mínimo aceitável.")
    else:
        _n = piloto.n_walter(icc_esp, icc_min, alfa, poder); _nt = piloto.n_com_perdas(_n, perdas)
        m1, m2 = st.columns(2)
        m1.metric("Participantes necessários", _n)
        m2.metric(f"Recrutar (com {perdas:.0%} de perdas)", _nt)
        st.markdown(
            f"> O tamanho amostral foi estimado a partir do estudo piloto (8 participantes). Considerando o coeficiente de correlação "
            f"intraclasse do pico de valgo dinâmico observado no piloto ({icc_esp:.2f}) e o valor mínimo aceitável de {icc_min:.2f}, "
            f"com teste unilateral, nível de significância de {alfa:.0%} e poder de {poder:.0%} (Walter, Eliasziw e Donner, 1998), "
            f"são necessários {_n} participantes. Prevendo {perdas:.0%} de perdas, serão recrutados {_nt} participantes.")
    _png_pil = io.BytesIO(); _fig_pil.savefig(_png_pil, dpi=200, bbox_inches="tight")
    st.download_button("🖼️ Figura do estudo piloto (PNG)", _png_pil.getvalue(), "estudo_piloto_8_participantes.png", "image/png")

# ══════════════════════════════════════════════ aba: análise individual
with aba_ind:
    # ══════════════════════════════════════════════ barra lateral: arquivos e opções
    with st.sidebar:
        st.header("1 · Carregar arquivos")
        arquivos = st.file_uploader("Arquivos de UMA coleta: Kinem (.txt) + acelerômetro e giroscópio da coxa, da perna e do L5",
                                    type=["txt", "csv"], accept_multiple_files=True)
    if not arquivos:
        st.info("👈 Carregue os arquivos na barra lateral para começar. O app reconhece cada arquivo pelo nome "
                "(`Kinem_...`, `..._coxa_..._acelData`, `..._perna_..._gyroData`, `..._l5_...`).")
        st.stop()
    
    nomes = [a.name for a in arquivos]
    auto = {}
    for a in arquivos:
        p = ind.papel_do_arquivo(a.name)
        if p and p not in auto:
            auto[p] = a.name
    
    with st.sidebar:
        st.header("2 · Identificação")
        escolha = {}
        for papel, rotulo in PAPEIS.items():
            opcoes = [NENHUM] + nomes
            escolha[papel] = st.selectbox(rotulo, opcoes, index=opcoes.index(auto[papel]) if papel in auto else 0, key=f"sel_{papel}")
        st.header("3 · Opções")
        lado = st.radio("Perna testada", ["direito", "esquerdo"], horizontal=True)
        n_rep = st.slider("Repetições analisadas", 3, 6, 4,
                          help="As mais consistentes pela excursão de flexão. O celular não entra no critério de escolha.")
        fator = st.number_input("Fator de escala da flexão do celular", 0.5, 1.5, ind.FATOR_PADRAO, 0.001, format="%.3f",
                                help="Fator único estimado no estudo piloto (8 participantes, validação cruzada).")
        orient = st.checkbox("Celular do L5 na orientação padrão", value=False,
                             help="Tela para fora e parte de cima para cima. Só assim dá para saber o LADO da inclinação lateral.")
    
    faltando = [PAPEIS[p] for p in ("coxa_acc", "coxa_gyr", "perna_acc", "perna_gyr") if escolha[p] == NENHUM]
    if faltando:
        st.error("Faltam arquivos obrigatórios: " + "; ".join(faltando))
        st.stop()
    
    # grava os arquivos uma vez por conjunto (e reinicia a análise se o conjunto ou as opções mudarem)
    por_nome = {a.name: a for a in arquivos}
    conteudos = {p: por_nome[n].getvalue() for p, n in escolha.items() if n != NENHUM}
    assinatura = hashlib.md5(("|".join(f"{p}:{len(c)}:{hashlib.md5(c).hexdigest()}" for p, c in sorted(conteudos.items()))).encode()).hexdigest()
    if st.session_state.get("assinatura") != assinatura:
        st.session_state.assinatura = assinatura
        st.session_state.pasta = ind.salvar_arquivos(conteudos)
        st.session_state.pop("res", None)
    opcoes_atuais = (lado, n_rep, round(fator, 4), orient)
    if st.session_state.get("opcoes") != opcoes_atuais:
        st.session_state.opcoes = opcoes_atuais
        st.session_state.pop("res", None)
    pasta = st.session_state.pasta
    
    # ══════════════════════════════════════════════ 1 · dados brutos
    st.header("1 · Dados brutos")
    feito("• <b>Nada foi filtrado nem sincronizado.</b> Cada arquivo aparece no próprio tempo dele (zero = primeira amostra).<br>"
          "• Celulares: valores exatamente como gravados (acelerômetro em m/s², giroscópio em rad/s), na taxa original do aparelho.<br>"
          "• Kinem: posição vertical de cada marcador; só foi reamostrado para 100 Hz e as falhas curtas de marcador foram preenchidas por interpolação linear.<br>"
          "• Sem remoção de tendência (detrend) em nenhuma etapa do app.")
    if st.toggle("👁 Mostrar sinais brutos (sem sincronização nem filtro)", value=False):
        @st.cache_data(show_spinner=False)
        def _brutos(_pasta, _assin):
            return ind.brutos(_pasta)
        br = _brutos(pasta, assinatura)
        for nome, d in br.items():
            with st.expander(nome, expanded=nome.startswith("Kinem")):
                fig = go.Figure()
                for k, y in d["series"].items():
                    tt, yy = reduzir(d["t"], y)
                    fig.add_trace(go.Scatter(x=tt, y=yy, name=k, mode="lines", line=dict(width=1)))
                fig.update_layout(height=280, margin=dict(l=10, r=10, t=10, b=30), xaxis_title="tempo do próprio arquivo (s)",
                                  legend=dict(orientation="h", y=1.12))
                st.plotly_chart(fig, width="stretch")
    
    # ══════════════════════════════════════════════ 2 · sincronização
    st.header("2 · Sincronização")
    feito("• <b>Reamostragem:</b> todos os sinais em 100 Hz, na grade de tempo do Kinem.<br>"
          "• <b>Pré-filtro dos celulares:</b> passa-baixa Butterworth de 2ª ordem, 10 Hz, sem atraso (tira ruído de alta frequência).<br>"
          "• <b>Atraso de cada celular:</b> correlação cruzada da velocidade angular do segmento — no Kinem, calculada pela orientação coxa (trocânter→côndilo) e perna (côndilo→maléolo); no celular, pela norma do giroscópio. "
          "Antes da correlação, picos isolados de marcador são atenuados (mediana móvel de 11 amostras + corte no percentil 98). "
          "Depois, ajuste fino (±1,5 s) com a velocidade angular sagital, com sinal.<br>"
          "• <b>Arquivos trocados:</b> se o celular da 'coxa' combina melhor com a perna (e vice-versa), os dois são trocados automaticamente.<br>"
          "• <b>L5:</b> sincronizado pelo celular da coxa (acelerômetro e giroscópio separadamente; os dois atrasos precisam concordar em menos de 0,2 s).<br>"
          "• Sem Kinem: o celular da perna é sincronizado pelo da coxa.<br>"
          "• <b>Gráfico de conferência:</b> as duas velocidades angulares já alinhadas, com passa-baixa de 3 Hz e normalizadas pelo próprio máximo, só para visualização.")
    if st.button("🔗 Sincronizar e analisar", type="primary"):
        with st.spinner("Sincronizando e analisando…"):
            try:
                st.session_state.res = ind.analisar(pasta, n_rep=n_rep, fator=fator, l5_orientacao_padrao=orient, lado=lado)
            except Exception as e:
                st.session_state.pop("res", None)
                st.error(f"Não foi possível analisar esta coleta: {e}")
    res = st.session_state.get("res")
    if res is None:
        st.info("Clique em **Sincronizar e analisar** para continuar.")
        st.stop()
    
    if res["modo"] == "validação":
        st.success("Modo **validação**: celular comparado com a cinemetria (método validado no estudo piloto).")
    else:
        st.warning("Modo **só celular** (sem Kinem): **experimental, ainda não validado**. "
                   "O valgo precisa da cinemetria ou da orientação padrão dos aparelhos.")
    qual = pd.DataFrame(res["qualidade"], columns=["Item", "Valor", "OK"])
    qual["OK"] = qual["OK"].map(lambda x: "✅" if bool(x) else "⚠️")
    st.dataframe(qual, hide_index=True, width="stretch")
    
    s = res["serie"]; t = s["t"]
    st.markdown("**Conferência do alinhamento** — velocidade angular depois da sincronização (cada curva normalizada pelo próprio máximo). "
                "Os picos devem coincidir no tempo.")
    cols = st.columns(len(s["sinc"]))
    for col, (nome, d) in zip(cols, s["sinc"].items()):
        norm = lambda y: y / (np.nanpercentile(y, 99) or 1)
        tt, ref, cel = reduzir(t, norm(d["ref"]), norm(d["cel"]))
        fig = go.Figure([go.Scatter(x=tt, y=ref, name=d["ref_nome"], line=dict(color=KC, width=1.2)),
                         go.Scatter(x=tt, y=cel, name=f"celular — {nome.lower()}", line=dict(color=CC, width=1.2))])
        fig.update_layout(title=f"{nome} (atraso aplicado: {d['atraso']:.2f} s)", height=260, margin=dict(l=10, r=10, t=40, b=30),
                          legend=dict(orientation="h", y=-0.25), xaxis_title="tempo (s)")
        col.plotly_chart(fig, width="stretch")
    
    # ══════════════════════════════════════════════ 3 · registro completo
    st.header("3 · Registro completo")
    feito("• <b>Flexão do joelho — cinemetria:</b> ângulo 3D entre coxa e perna; passa-baixa de 6 Hz (2ª ordem) e depois o filtro final de 1 Hz (Butterworth 4ª ordem, sem atraso). "
          "Sem zero: o valor absoluto inclui o desalinhamento dos marcadores (por isso em pé não dá 0°).<br>"
          "• <b>Flexão do joelho — celulares:</b> inclinação da coxa e da perna por filtro complementar (98% giroscópio integrado + 2% acelerômetro; o acelerômetro corrige a deriva do giroscópio, por isso não há detrend), "
          "joelho = coxa − perna, zero nos 2 primeiros segundos, filtro final de 1 Hz. <b>Ainda sem o fator de escala.</b><br>"
          "• <b>L5 — cinemetria:</b> posição do marcador em cm, filtro final de 1 Hz. Vertical com zero em pé antes das repetições; lateral projetada na linha L5→trocânter.<br>"
          "• <b>L5 — celular:</b> inclinação pelo acelerômetro com passa-baixa de 1 Hz (2ª ordem), em relação à postura em pé; a direção 'anterior' é a direção em que o tronco mais inclina.<br>"
          "• <b>Repetições:</b> picos de flexão da cinemetria (ou do celular, sem Kinem) a partir de 5 s após o platô, com proeminência de 15° e excursão maior que 20°; o primeiro pico isolado é descartado.")
    reps = res["repeticoes"]
    tem_l5k = "l5_vert" in s
    tem_l5c = res["l5"] is not None
    paineis = ["Flexão do joelho (°) — sem correção"]
    if tem_l5k: paineis += ["L5 (cinemetria) — deslocamento vertical (cm, zero em pé; negativo = desce)",
                            "L5 (cinemetria) — deslocamento lateral (cm; + = para o lado da perna de apoio)"]
    if tem_l5c: paineis += ["L5 (celular) — inclinação anterior do tronco (°)"]
    fig = make_subplots(rows=len(paineis), cols=1, shared_xaxes=True, subplot_titles=paineis, vertical_spacing=0.06)
    for rr in range(1, len(paineis) + 1):
        if s.get("plat"):
            fig.add_vrect(x0=s["plat"][0], x1=s["plat"][1], fillcolor="rgba(150,150,150,0.15)", line_width=0, row=rr, col=1)
        fig.add_vrect(x0=reps.t.min() - 3, x1=reps.t.max() + 3, fillcolor="rgba(31,78,121,0.07)", line_width=0, row=rr, col=1)
    if "flex_kinem_bruto" in s:
        tt, y = reduzir(t, s["flex_kinem_bruto"]); fig.add_trace(go.Scatter(x=tt, y=y, name="cinemetria", line=dict(color=KC, width=1.6)), row=1, col=1)
    tt, y = reduzir(t, np.where(s["valid"], s["flex_cel_bruto"], np.nan))
    fig.add_trace(go.Scatter(x=tt, y=y, name="celulares", line=dict(color=CC, width=1.6)), row=1, col=1)
    ref_pk = s["flex_kinem_bruto"] if "flex_kinem_bruto" in s else s["flex_cel_bruto"]
    for usada, simb, nome in [(True, "triangle-down", "repetição usada"), (False, "x", "repetição não usada")]:
        rr_ = reps[reps.usada == usada]
        if len(rr_):
            fig.add_trace(go.Scatter(x=rr_.t, y=np.interp(rr_.t, t, np.nan_to_num(ref_pk)) + 4, mode="markers",
                                     marker=dict(symbol=simb, size=11, color="#333"), name=nome), row=1, col=1)
    row = 1
    if tem_l5k:
        row += 1; tt, y = reduzir(t, s["l5_vert"]); fig.add_trace(go.Scatter(x=tt, y=y, name="L5 — cinemetria", line=dict(color=L5C, width=1.6)), row=row, col=1)
        row += 1; tt, y = reduzir(t, s["l5_ml"]); fig.add_trace(go.Scatter(x=tt, y=y, showlegend=False, line=dict(color=L5C, width=1.6)), row=row, col=1)
    if tem_l5c:
        row += 1; tt, y = reduzir(t, np.where(res["l5"]["ok"], res["l5"]["sag"], np.nan))
        fig.add_trace(go.Scatter(x=tt, y=y, name="L5 — celular", line=dict(color="#7a4fa0", width=1.6)), row=row, col=1)
    fig.update_layout(height=230 * len(paineis) + 60, margin=dict(l=10, r=10, t=50, b=30), legend=dict(orientation="h", y=1.04))
    fig.update_xaxes(title_text="tempo (s)", row=len(paineis), col=1)
    st.plotly_chart(fig, width="stretch")
    st.caption("Faixa cinza: platô (calibração). Faixa azul: fase de teste. O celular do L5 só aparece se a sincronização dele com o celular da coxa for confiável.")
    
    # ══════════════════════════════════════════════ 4 · análise das repetições
    st.header("4 · Análise das repetições")
    feito("• <b>Zero em pé:</b> flexão zerada no segundo mais parado dentro dos 8 s antes da primeira repetição (mesma janela nos dois métodos).<br>"
          "• <b>Fator de escala:</b> flexão do celular multiplicada pelo fator (padrão 0,894, do estudo piloto).<br>"
          "• <b>Valgo, inclinação da perna, deslocamento lateral do L5 e inclinação do L5:</b> zerados de novo antes de cada descida (mediana entre 2,5 e 1,8 s antes do pico), para tirar deriva lenta.<br>"
          "• <b>Valores por repetição:</b> pico de flexão e de valgo em ±0,6 s em torno do pico; excursão = pico − menor valor nos 2,5 s anteriores; descida do L5 = menor posição vertical em ±0,8 s.<br>"
          "• <b>Repetições usadas:</b> as N com excursão de flexão mais próxima da mediana, escolhidas só pela referência — nunca pela concordância com o celular.<br>"
          "• Todos os sinais já passaram pelo filtro final de 1 Hz.")
    u = reps[reps.usada]
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Pico de flexão do joelho", f"{u.flex_cel.mean():.1f}°")
    if "valgo_cel" in u:
        m2.metric("Pico de valgo do joelho", f"{u.valgo_cel.mean():+.1f}°", help="+ = joelho medial (valgo); − = varo.")
    if "tronco_anterior" in u:
        m3.metric("Inclinação anterior do L5", f"{u.tronco_anterior.mean():.1f}°")
        m4.metric("Inclinação lateral do L5", (f"{u.tronco_lateral.mean():+.1f}°" if orient else f"{u.tronco_lateral.mean():.1f}° (sem lado)"))
    
    st.subheader("Resumo por medida")
    st.dataframe(res["resumo"].round(1), hide_index=True, width="stretch")
    
    st.subheader("Quadro no formato da escala clínica")
    def _v(col, fmt="{:.1f}°"):
        return fmt.format(u[col].mean()) if col in u and u[col].notna().any() else "—"
    quadro = pd.DataFrame([
        ["Joelho medial (valgo)", "Pico de valgo do joelho", _v("valgo_cel", "{:+.1f}°"), ind.REFERENCIA_PILOTO["Pico de valgo do joelho (°)"]],
        ["Profundidade da descida", "Pico de flexão do joelho", _v("flex_cel"), ind.REFERENCIA_PILOTO["Pico de flexão do joelho (°)"]],
        ["Profundidade da descida (corpo)", "Descida do L5 — cinemetria", _v("l5_desce_cm", "{:.1f} cm"), ind.REFERENCIA_PILOTO["Descida do L5 — cinemetria (cm)"]],
        ["Pelve desloca para o lado", "Deslocamento lateral do L5 — cinemetria", _v("l5_lateral_cm", "{:+.1f} cm"), ind.REFERENCIA_PILOTO["Deslocamento lateral do L5 — cinemetria (cm)"]],
        ["Tronco inclinado (frente)", "Inclinação anterior do L5", _v("tronco_anterior"), ind.REFERENCIA_PILOTO["Inclinação anterior do L5 (°)"]],
        ["Tronco/pelve inclinados (lado)", "Inclinação lateral do L5", _v("tronco_lateral", "{:+.1f}°" if orient else "{:.1f}°"), ind.REFERENCIA_PILOTO["Inclinação lateral do L5 (°)"]],
        ["Apoio instável", "Oscilação lateral do L5", _v("oscilacao_lateral", "{:.2f} m/s²"), ind.REFERENCIA_PILOTO["Oscilação lateral do L5 (m/s²)"]],
    ], columns=["Critério clínico", "Medida do celular", "Valor (média)", "Faixa no estudo piloto (saudáveis)"])
    st.dataframe(quadro, hide_index=True, width="stretch")
    st.caption("Faixas de 8 adultos saudáveis: contexto, não pontos de corte. O item 'uso dos braços' da escala não é medido pelos sensores.")
    
    st.subheader("Figura da fase de teste")
    fig_mpl = ind.figura(res)
    st.pyplot(fig_mpl)
    
    st.subheader("Por repetição")
    st.dataframe(bonito(reps.round(1)), hide_index=True, width="stretch")
    
    # ══════════════════════════════════════════════ 5 · fases
    st.header("5 · Fases: preparo, descida e subida")
    feito("• Fases definidas na curva de flexão já filtrada (1 Hz) e zerada: cinemetria quando houver; senão, celular.<br>"
          f"• <b>Início da descida:</b> quando a flexão passa {int(ind.LIMIAR_FASE * 100)}% da excursão acima do vale anterior. <b>Fim da subida:</b> quando volta a esse nível.<br>"
          "• <b>Preparo:</b> trecho contínuo abaixo do limiar logo antes da descida (até 3 s). Entre repetições seguidas ele é curto.<br>"
          "• <b>Velocidade:</b> derivada da flexão do celular. <b>Duração pelo celular:</b> as mesmas fases detectadas na curva do celular, para comparar o tempo com a cinemetria.<br>"
          "• Por fase: amplitude e velocidade de flexão, pico de valgo, deslocamento do L5 e inclinação do tronco.")
    fz, fr = res["fases"], res["fases_resumo"]
    if fz is None or fz.empty:
        st.info("Não foi possível dividir as fases nesta coleta.")
    else:
        tem_l5 = res["l5"] is not None
        linhas = 3 if ("valgo_cel" in s and tem_l5) else (2 if ("valgo_cel" in s or tem_l5) else 1)
        titulos = ["Flexão do joelho (°) — zero em pé, com fator de escala"]
        if "valgo_cel" in s: titulos.append("Valgo (+) / varo (−) do joelho (°)")
        if tem_l5: titulos.append("Inclinação anterior do L5 (°)")
        fig = make_subplots(rows=linhas, cols=1, shared_xaxes=True, subplot_titles=titulos, vertical_spacing=0.08)
        t0, t1 = fz.inicio_s.min() - 1, fz.fim_s.max() + 1
        m = (t > t0) & (t < t1) & s["valid"]
        tt, = reduzir(t[m])
        def _add(row, y, nome, cor, show):
            _, yy = reduzir(t[m], y[m]); fig.add_trace(go.Scatter(x=tt, y=yy, name=nome, line=dict(color=cor, width=1.6), showlegend=show), row=row, col=1)
        row = 1
        if "flex_kinem" in s: _add(row, s["flex_kinem"], "cinemetria", KC, True)
        _add(row, s["flex_cel"], "celulares", CC, True)
        if "valgo_cel" in s:
            row += 1; _add(row, s["valgo_kinem"], "cinemetria", KC, False); _add(row, s["valgo_cel"], "celulares", CC, False)
        if tem_l5:
            row += 1; _add(row, np.where(res["l5"]["ok"], res["l5"]["sag"], np.nan), "L5", L5C, True)
        for _, r in fz.iterrows():
            for rr in range(1, linhas + 1):
                fig.add_vrect(x0=r.inicio_s, x1=r.fim_s, fillcolor=COR_FASE[r.fase], line_width=0, row=rr, col=1)
        for fase, cor in COR_FASE.items():
            fig.add_trace(go.Scatter(x=[None], y=[None], mode="markers", marker=dict(size=12, color=cor, symbol="square"), name=fase))
        fig.update_layout(height=260 * linhas, margin=dict(l=10, r=10, t=40, b=30), legend=dict(orientation="h", y=1.06))
        fig.update_xaxes(title_text="tempo (s)", row=linhas, col=1)
        st.plotly_chart(fig, width="stretch")
    
        st.subheader("Resumo por fase (média e desvio padrão das repetições usadas)")
        st.dataframe(bonito(fr.round(2)), hide_index=True, width="stretch")
        st.subheader("Fases por repetição")
        st.dataframe(bonito(fz.round(2)), hide_index=True, width="stretch")
    
    # ══════════════════════════════════════════════ 6 · exportar
    st.header("6 · Exportar")
    feito("• Excel com as abas Resumo, Por_repeticao, Qualidade, Fases, Fases_resumo e Parametros (valores arredondados em 2 casas).<br>"
          "• Figura da fase de teste em PNG, 200 dpi.")
    png = io.BytesIO(); fig_mpl.savefig(png, dpi=200, bbox_inches="tight")
    d1, d2 = st.columns(2)
    d1.download_button("📥 Excel com os resultados (inclui fases)", ind.excel(res), "step_down_resultados.xlsx",
                       "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")
    d2.download_button("🖼️ Figura da fase de teste (PNG)", png.getvalue(), "step_down_fase_de_teste.png", "image/png")
    
    with st.expander("ℹ️ Como os valores são calculados"):
        st.markdown("""
    - **Sincronização:** correlação cruzada da velocidade angular de cada segmento (celular × cinemetria); o L5 é sincronizado pelo celular da coxa (acelerômetro e giroscópio precisam concordar). Arquivos de coxa e perna trocados são detectados e corrigidos.
    - **Cinemetria:** flexão = ângulo 3D entre coxa (trocânter→côndilo) e perna (côndilo→maléolo); valgo no plano frontal da orientação do participante (não nos eixos fixos do laboratório).
    - **Celulares:** eixo de flexão por componentes principais do giroscópio; inclinação de cada segmento por filtro complementar (flexão) ou só pelo acelerômetro (plano frontal e L5).
    - **Todos os sinais:** passa-baixa de 1 Hz. Flexão zerada em pé antes das repetições e multiplicada pelo fator de escala; valgo e L5 zerados antes de cada descida.
    - **Repetições:** as N mais consistentes pela excursão de flexão — nunca escolhidas pela concordância com o celular.
    - **L5 na cinemetria:** marcador de L5 em centímetros, zerado em pé antes das repetições. Vertical: quanto o corpo desce. Lateral: ao longo da linha L5→trocânter (+ = para o lado da perna de apoio), zerado antes de cada descida.
    - **Fases:** limiar de 10% da excursão para início da descida e fim da subida; preparo = até 3 s parado antes da descida.
    """)
