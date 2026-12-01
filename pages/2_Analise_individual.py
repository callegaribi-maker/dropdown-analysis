"""
Página: Análise individual do Lateral Step-Down Test (joelho + L5).

Usa o método validado no estudo piloto (8 participantes): ângulo 3D da cinemetria, plano frontal
pela orientação do participante, sincronização pela velocidade angular, filtro de 1 Hz, zero em pé,
fator de escala único na flexão e as 4 repetições mais consistentes.
"""
import io
import os
import sys

import pandas as pd
import streamlit as st

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from stepdown import individual as ind  # noqa: E402

st.set_page_config(page_title="Análise individual — Step-Down", layout="wide")
st.title("🦵 Análise individual — Lateral Step-Down Test")
st.caption("Joelho (flexão e valgo) e tronco/pelve (celular em L5), por repetição. "
           "Com o arquivo do Kinem, o celular é comparado com a cinemetria; sem ele, roda o modo só celular (experimental).")

PAPEIS = {
    "kinem": "Kinem (cinemetria) — opcional",
    "coxa_acc": "Coxa — acelerômetro", "coxa_gyr": "Coxa — giroscópio",
    "perna_acc": "Perna/tornozelo — acelerômetro", "perna_gyr": "Perna/tornozelo — giroscópio",
    "l5_acc": "L5 — acelerômetro (opcional)", "l5_gyr": "L5 — giroscópio (opcional)",
}
NENHUM = "— nenhum —"

# ───────────────────────────── 1. arquivos
st.header("1 · Arquivos da coleta")
arquivos = st.file_uploader("Envie os arquivos de UMA coleta (Kinem .txt e os .txt/.csv dos celulares)",
                            type=["txt", "csv"], accept_multiple_files=True)
if not arquivos:
    st.info("Envie os arquivos para começar. O app reconhece cada um pelo nome "
            "(ex.: `Kinem_Nome_step_d.txt`, `Nome_coxa_..._acelData...`, `Nome_perna_..._gyroData...`, `Nome_l5_...`).")
    st.stop()

nomes = [a.name for a in arquivos]
auto = {}
for a in arquivos:
    p = ind.papel_do_arquivo(a.name)
    if p and p not in auto:
        auto[p] = a.name

st.markdown("**Confira a identificação** (corrija se algum arquivo foi reconhecido errado):")
escolha = {}
c1, c2 = st.columns(2)
for i, (papel, rotulo) in enumerate(PAPEIS.items()):
    col = c1 if i % 2 == 0 else c2
    opcoes = [NENHUM] + nomes
    escolha[papel] = col.selectbox(rotulo, opcoes, index=opcoes.index(auto[papel]) if papel in auto else 0, key=f"sel_{papel}")

# ───────────────────────────── 2. opções
st.header("2 · Opções")
o1, o2, o3, o4 = st.columns(4)
lado = o1.radio("Perna testada", ["direito", "esquerdo"], horizontal=True)
n_rep = o2.slider("Repetições analisadas", 3, 6, 4,
                  help="As mais consistentes pela excursão de flexão (cinemetria, ou celular no modo só celular). "
                       "O celular não entra no critério de escolha.")
fator = o3.number_input("Fator de escala da flexão do celular", 0.5, 1.5, ind.FATOR_PADRAO, 0.001, format="%.3f",
                        help="Fator único estimado no estudo piloto (8 participantes, validação cruzada).")
orient = o4.checkbox("Celular do L5 na orientação padrão", value=False,
                     help="Tela para fora e parte de cima para cima. Só assim dá para saber o LADO da inclinação lateral; "
                          "sem isso, a inclinação lateral sai só em graus, sem lado.")

if not st.button("▶️ Analisar", type="primary"):
    st.stop()

faltando = [PAPEIS[p] for p in ("coxa_acc", "coxa_gyr", "perna_acc", "perna_gyr") if escolha[p] == NENHUM]
if faltando:
    st.error("Faltam arquivos obrigatórios: " + "; ".join(faltando))
    st.stop()

por_nome = {a.name: a for a in arquivos}
conteudos = {p: por_nome[n].getvalue() for p, n in escolha.items() if n != NENHUM}
with st.spinner("Processando…"):
    try:
        res = ind.analisar(ind.salvar_arquivos(conteudos), n_rep=n_rep, fator=fator,
                           l5_orientacao_padrao=orient, lado=lado)
    except Exception as e:  # mensagem clara em vez de traceback
        st.error(f"Não foi possível analisar esta coleta: {e}")
        st.stop()

# ───────────────────────────── 3. resultados
st.header("3 · Resultados")
if res["modo"] == "validação":
    st.success("Modo **validação**: celular comparado com a cinemetria (método validado no estudo piloto).")
else:
    st.warning("Modo **só celular** (sem Kinem): **experimental, ainda não validado**. "
               "Só a flexão do joelho e o L5 são calculados; o valgo precisa da cinemetria ou da orientação padrão dos aparelhos.")

st.subheader("Qualidade da coleta")
qual = pd.DataFrame(res["qualidade"], columns=["Item", "Valor", "OK"])
qual["OK"] = qual["OK"].map(lambda x: "✅" if bool(x) else "⚠️")
st.dataframe(qual, hide_index=True, use_container_width=True)

u = res["repeticoes"][res["repeticoes"].usada]
m1, m2, m3, m4 = st.columns(4)
m1.metric("Pico de flexão do joelho", f"{u.flex_cel.mean():.1f}°",
          help="Média das repetições analisadas, pelo celular (zero em pé, com fator de escala).")
if "valgo_cel" in u:
    m2.metric("Pico de valgo do joelho", f"{u.valgo_cel.mean():+.1f}°", help="+ = joelho medial (valgo); − = varo.")
if "tronco_anterior" in u:
    m3.metric("Inclinação anterior do L5", f"{u.tronco_anterior.mean():.1f}°")
    m4.metric("Inclinação lateral do L5", (f"{u.tronco_lateral.mean():+.1f}°" if orient else f"{u.tronco_lateral.mean():.1f}° (sem lado)"),
              help="Com a orientação padrão: + = para o lado da perna de apoio (compensação do tronco); − = para o lado oposto (queda da pelve).")

st.subheader("Resumo por medida")
st.dataframe(res["resumo"].round(1), hide_index=True, use_container_width=True)

st.subheader("Quadro no formato da escala clínica")
def _v(col, fmt="{:.1f}°"):
    return fmt.format(u[col].mean()) if col in u and u[col].notna().any() else "—"
quadro = pd.DataFrame([
    ["Joelho medial (valgo)", "Pico de valgo do joelho", _v("valgo_cel", "{:+.1f}°"), ind.REFERENCIA_PILOTO["Pico de valgo do joelho (°)"]],
    ["Profundidade da descida", "Pico de flexão do joelho", _v("flex_cel"), ind.REFERENCIA_PILOTO["Pico de flexão do joelho (°)"]],
    ["Tronco inclinado (frente)", "Inclinação anterior do L5", _v("tronco_anterior"), ind.REFERENCIA_PILOTO["Inclinação anterior do L5 (°)"]],
    ["Tronco/pelve inclinados (lado)", "Inclinação lateral do L5", _v("tronco_lateral", "{:+.1f}°" if orient else "{:.1f}°"), ind.REFERENCIA_PILOTO["Inclinação lateral do L5 (°)"]],
    ["Apoio instável", "Oscilação lateral do L5", _v("oscilacao_lateral", "{:.2f} m/s²"), ind.REFERENCIA_PILOTO["Oscilação lateral do L5 (m/s²)"]],
], columns=["Critério clínico", "Medida do celular", "Valor (média)", "Faixa no estudo piloto (saudáveis)"])
st.dataframe(quadro, hide_index=True, use_container_width=True)
st.caption("As faixas vêm de 8 adultos saudáveis e servem de contexto, não são pontos de corte. "
           "O item 'uso dos braços' da escala não é medido pelos sensores.")

st.subheader("Figura")
fig = ind.figura(res)
st.pyplot(fig)

st.subheader("Por repetição")
st.dataframe(res["repeticoes"].round(1), hide_index=True, use_container_width=True)

st.subheader("Baixar")
png = io.BytesIO(); fig.savefig(png, dpi=200, bbox_inches="tight")
d1, d2 = st.columns(2)
d1.download_button("📥 Excel com os resultados", ind.excel(res), "step_down_individual.xlsx",
                   "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")
d2.download_button("🖼️ Figura (PNG)", png.getvalue(), "step_down_individual.png", "image/png")

with st.expander("ℹ️ Como os valores são calculados"):
    st.markdown("""
- **Sincronização:** correlação cruzada da velocidade angular de cada segmento (celular × cinemetria); o L5 é sincronizado pelo celular da coxa (acelerômetro e giroscópio precisam concordar).
- **Cinemetria:** flexão = ângulo 3D entre coxa (trocânter→côndilo) e perna (côndilo→maléolo); valgo no plano frontal da orientação do participante (não nos eixos fixos do laboratório).
- **Celulares:** eixo de flexão por componentes principais do giroscópio; inclinação de cada segmento por filtro complementar (flexão) ou só pelo acelerômetro (plano frontal e L5).
- **Todos os sinais:** filtro passa-baixa de 1 Hz. Flexão zerada em pé antes das repetições e multiplicada pelo fator de escala; valgo e L5 zerados antes de cada descida.
- **Repetições:** as N mais consistentes pela excursão de flexão — nunca escolhidas pela concordância com o celular.
""")
