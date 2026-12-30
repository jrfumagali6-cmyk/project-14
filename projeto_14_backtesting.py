####### projeto 14


##########################################################
# PROJETO 14
# VALUE AT RISK (VaR), CVar (Conditional Value at Risk) e EVT (Extreme Value Theory) NOS COMBUSTIVEIS
#
# Autor: Junior
##########################################################

import streamlit as st
import pandas as pd
import numpy as np
import unicodedata

import plotly.graph_objects as go
import plotly.express as px

from scipy.stats import norm
from scipy.stats import t
from scipy.stats import skew
from scipy.stats import kurtosis
from scipy.stats import genpareto, chi2
from scipy.special import xlogy


from datetime import datetime

##########################################################
# CONFIGURAÇÃO
##########################################################

st.set_page_config(
    page_title="Projeto 14 - Value at Risk, Conditional Value at Risk e Extreme Value Theory nos Combustíveis",
    page_icon="📉",
    layout="wide"
)

##########################################################
# TÍTULO
##########################################################

st.title("📉 Projeto 14")
st.subheader("Value at Risk (VaR), Conditional Value at Risk (CVaR) e Extreme Value Theory (EVT) nos combustiveis")

st.markdown(
"""
Este aplicativo calcula o Value at Risk utilizando:

- VaR Histórico / CVaR Histórico
- VaR Normal / CVaR Normal
- VaR Student-t / CVaR Student-t (simulação)
- EVT (Extreme Value Theory)
- Backtesting do VaR: Kupiec e Christoffersen
"""
)

st.divider()

##########################################################
# SIDEBAR
##########################################################

st.sidebar.header("Configurações")

produto = st.sidebar.text_input(
    "COMBUSTIVEL",
    "GASOLINA COMUM"
)

ESTADO = st.sidebar.text_input(
    "ESTADO",
    "SAO PAULO"
)


confianca = st.sidebar.selectbox(
    "Nível de confiança",
    [0.95,0.99]
)

capital = st.sidebar.number_input(
    "Capital Investido (R$)",
    value=100000.0,
    step=1000.0
)

#####################
### DOWNLOAD DOS  DADOS
################

@st.cache_data
def carregar_anp():

    url1 = "https://www.gov.br/anp/pt-br/assuntos/precos-e-defesa-da-concorrencia/precos/precos-revenda-e-de-distribuicao-combustiveis/shlp/2001-2012/mensal-estados-2001-a-2012.xlsx"

    url2 = "https://www.gov.br/anp/pt-br/assuntos/precos-e-defesa-da-concorrencia/precos/precos-revenda-e-de-distribuicao-combustiveis/shlp/mensal/mensal-estados-desde-jan2013.xlsx"

    df1 = pd.read_excel(url1, header=12)
    df2 = pd.read_excel(url2, header=16)

    df = pd.concat([df1, df2], ignore_index=True)

    mapeamento = {
    "PRECO MÉDIO REVENDA": "PREÇO MÉDIO REVENDA",
    "PRECO MÍNIMO REVENDA": "PREÇO MÍNIMO REVENDA",
    "PRECO MÁXIMO REVENDA": "PREÇO MÁXIMO REVENDA",
    "PRECO MÉDIO DISTRIBUIÇÃO": "PREÇO MÉDIO DISTRIBUIÇÃO",
    "PRECO MÍNIMO DISTRIBUIÇÃO": "PREÇO MÍNIMO DISTRIBUIÇÃO",
    "PRECO MÁXIMO DISTRIBUIÇÃO": "PREÇO MÁXIMO DISTRIBUIÇÃO",
    }

    for antiga, nova in mapeamento.items():
        if antiga in df.columns:
            df[nova] = df[nova].fillna(df[antiga])
            df.drop(columns=antiga, inplace=True)

    
    # PADRONIZA PRODUTO
    df["PRODUTO"] = (
        df["PRODUTO"]
        .astype(str)
        .str.normalize("NFKD")
        .str.encode("ascii", errors="ignore")
        .str.decode("utf-8")
        .str.upper()
        .str.strip()
    )
    

    df["MÊS"] = pd.to_datetime(df["MÊS"])

    return df

##########################################################
# CARREGA BASE COMPLETA
##########################################################

df_total = carregar_anp()

if df_total.empty:

    st.error("Não foi possível baixar os dados.")

    st.stop()


##########################################################
# FILTRO
##########################################################

df = (
    df_total[
        (df_total["PRODUTO"] == produto) &
        (df_total["ESTADO"] == ESTADO)
    ]
    .sort_values("MÊS")
    .copy()
)

# Retorno logarítmico
df["RETORNO"] = np.log(
    df["PREÇO MÉDIO REVENDA"] /
    df["PREÇO MÉDIO REVENDA"].shift(1)
)

df["RETORNO"] = df["RETORNO"].replace(
    [np.inf, -np.inf],
    np.nan
)

df.dropna(subset=["RETORNO"], inplace=True)


if df.empty:

    st.error("Nenhum dado encontrado.")

    st.stop()

##########################################################
# ESTATÍSTICAS
##########################################################

preco_atual = df["PREÇO MÉDIO REVENDA"].iloc[-1]

retorno_medio = df["RETORNO"].mean()

volatilidade = df["RETORNO"].std()

assimetria = skew(df["RETORNO"])

curtose = kurtosis(df["RETORNO"])

retorno_max = df["RETORNO"].max()

retorno_min = df["RETORNO"].min()

##########################################################
# ABAS
##########################################################

aba1,aba2,aba3,aba4, aba5, aba6, aba7 = st.tabs(

[
"Dashboard",
"Preço",
"Retornos",
"VaR",
"CVaR",
"EVT",
"Backtesting"
]

)

##########################################################
# DASHBOARD
##########################################################

with aba1:

    c1,c2,c3 = st.columns(3)

    c1.metric(
        "Preço Atual",
        f"{preco_atual:,.2f}"
    )

    c2.metric(
        "Retorno Médio",
        f"{retorno_medio:.3%}"
    )

    c3.metric(
        "Volatilidade",
        f"{volatilidade:.3%}"
    )

    st.write("")

    c4,c5,c6 = st.columns(3)

    c4.metric(
        "Assimetria",
        f"{assimetria:.3f}"
    )

    c5.metric(
        "Curtose",
        f"{curtose:.3f}"
    )

    c6.metric(
        "Observações",
        len(df)
    )

##########################################################
# ABA PREÇO
##########################################################

with aba2:

    fig = go.Figure()

    fig.add_trace(

        go.Scatter(

            x=df["MÊS"],
            y=df["PREÇO MÉDIO REVENDA"],
            mode="lines",
            name="Preço"

        )

    )

    fig.update_layout(

        title="Preço do combustivel",

        xaxis_title="Data",

        yaxis_title="Preço",

        template="plotly_white"

    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

##########################################################
# ABA RETORNOS
##########################################################

with aba3:

    fig = go.Figure()

    fig.add_trace(

        go.Scatter(

            x=df["MÊS"],

            y=df["RETORNO"],

            mode="lines",

            name="Retorno"

        )

    )

    fig.update_layout(

        title="Retornos Logarítmicos",

        xaxis_title="Data",

        yaxis_title="Retorno",

        template="plotly_white"

    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    st.subheader("Histograma")

    fig2 = px.histogram(

        df,

        x="RETORNO",

        nbins=60,

        marginal="box"

    )

    fig2.update_layout(
        template="plotly_white"
    )

    st.plotly_chart(
        fig2,
        use_container_width=True
    )

##########################################################
# ABA VAR
##########################################################

with aba4:

    st.header("Value at Risk (VaR)")

    retornos = df["RETORNO"]

    ######################################################
    # VaR Histórico
    ######################################################

    var_hist = np.quantile(
        retornos,
        1 - confianca
    )

    ######################################################
    # VaR Normal
    ######################################################

    media = retornos.mean()

    desvio = retornos.std()

    z = norm.ppf(
        1 - confianca
    )

    var_normal = media + z * desvio

    ######################################################
    # VaR Student-t
    ######################################################
    retornos = df["RETORNO"].dropna()

    # Remove infinito e valores inválidos
    retornos = retornos[np.isfinite(retornos)]


    graus_liberdade, loc, escala = t.fit(retornos)

    var_student = t.ppf(
        1 - confianca,
        graus_liberdade,
        loc=loc,
        scale=escala
    )

    ######################################################
    # VaR EM REAIS
    ######################################################

    perda_hist = abs(var_hist) * capital

    perda_normal = abs(var_normal) * capital

    perda_student = abs(var_student) * capital

    ######################################################
    # MÉTRICAS
    ######################################################

    c1, c2, c3 = st.columns(3)

    c1.metric(
        "VaR Histórico",
        f"{var_hist:.2%}"
    )

    c2.metric(
        "VaR Normal",
        f"{var_normal:.2%}"
    )

    c3.metric(
        "VaR Student-t",
        f"{var_student:.2%}"
    )

    st.divider()

    ######################################################
    # TABELA
    ######################################################

    resultado = pd.DataFrame({

        "Método":[
            "Histórico",
            "Normal",
            "Student-t"
        ],

        "VaR":[
            var_hist,
            var_normal,
            var_student
        ],

        "Perda (R$)":[
            perda_hist,
            perda_normal,
            perda_student
        ]

    })

    resultado["VaR"] = resultado["VaR"].map(
        lambda x: f"{x:.2%}"
    )

    resultado["Perda (R$)"] = resultado["Perda (R$)"].map(
        lambda x: f"R$ {x:,.2f}"
    )

    st.subheader("Resultados")

    st.dataframe(
        resultado,
        use_container_width=True,
        hide_index=True
    )

    ######################################################
    # GRÁFICO DOS RETORNOS
    ######################################################

    fig = go.Figure()

    fig.add_trace(

        go.Scatter(

            x=df["MÊS"],

            y=retornos,

            mode="lines",

            name="Retornos",

            line=dict(color="black")

        )

    )

    ######################################################

    fig.add_hline(

        y=var_hist,

        line_color="red",

        line_dash="dash",

        annotation_text="Histórico"

    )

    ######################################################

    fig.add_hline(

        y=var_normal,

        line_color="blue",

        line_dash="dash",

        annotation_text="Normal"

    )

    ######################################################

    fig.add_hline(

        y=var_student,

        line_color="green",

        line_dash="dash",

        annotation_text="Student"

    )

    ######################################################

    fig.update_layout(

        title="Comparação entre os modelos de VaR",

        xaxis_title="Data",

        yaxis_title="Retorno",

        template="plotly_white",

        height=600

    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    ######################################################
    # HISTOGRAMA COM VaR
    ######################################################

    fig2 = go.Figure()

    fig2.add_trace(

        go.Histogram(

            x=retornos,

            nbinsx=60,

            name="Retornos",

            opacity=0.75

        )

    )

    ######################################################

    fig2.add_vline(

        x=var_hist,

        line_color="red",

        annotation_text="Hist"

    )

    ######################################################

    fig2.add_vline(

        x=var_normal,

        line_color="blue",

        annotation_text="Normal"

    )

    ######################################################

    fig2.add_vline(

        x=var_student,

        line_color="green",

        annotation_text="Student"

    )

    ######################################################

    fig2.update_layout(

        title="Distribuição dos Retornos",

        template="plotly_white",

        bargap=0.05,

        height=550

    )

    st.plotly_chart(
        fig2,
        use_container_width=True
    )

##########################################################
# ABA CVaR
##########################################################

with aba5:

    st.header("Conditional Value at Risk (CVaR)")

    ######################################################
    # CVaR Histórico
    ######################################################

    cvar_hist = retornos[retornos <= var_hist].mean()

    ######################################################
    # CVaR Normal
    ######################################################

    cvar_normal = (media - desvio * norm.pdf(z) / (1 - confianca))

    ######################################################
    # CVaR Student-t por simulação
    ######################################################

    amostra_t = t.rvs(
    graus_liberdade,
    loc=loc,
    scale=escala,
    size=1_000_000,
    random_state=42
    )

    q_t_emp = np.quantile(
    amostra_t,
    1 - confianca
    )

    cvar_student = amostra_t[
    amostra_t <= q_t_emp
    ].mean()



    ######################################################
    # CVaR EM REAIS
    ######################################################

    perda_cvar_hist = abs(cvar_hist) * capital

    perda_cvar_normal = abs(cvar_normal) * capital

    perda_cvar_student = abs(cvar_student) * capital

    ######################################################
    # MÉTRICAS
    ######################################################

    c1, c2, c3 = st.columns(3)

    c1.metric(
        "CVaR Histórico",
        f"{cvar_hist:.2%}"
    )

    c2.metric(
        "CVaR Normal",
        f"{cvar_normal:.2%}"
    )

    c3.metric(
        "CVaR Student-t",
        f"{cvar_student:.2%}"
    )

    st.divider()

    ######################################################
    # TABELA
    ######################################################

    resultado_cvar = pd.DataFrame({
        "Método":[
            "Histórico",
            "Normal",
            "Student-t"
        ],

        "CVaR":[
            cvar_hist,
            cvar_normal,
            cvar_student
        ],

        "Perda (R$)":[
            perda_cvar_hist,
            perda_cvar_normal,
            perda_cvar_student
        ]

    })

    resultado_cvar["CVaR"] = resultado_cvar["CVaR"].map(
        lambda x: f"{x:.2%}" 
    )

    resultado_cvar["Perda (R$)"] = resultado_cvar["Perda (R$)"].map(
        lambda x: f"R$ {x:,.2f}"
    )

    st.subheader("Resultados")
    st.dataframe(
        resultado_cvar,
        use_container_width=True,
        hide_index=True
    )

######################################################
# GRÁFICO DOS RETORNOS - VaR x CVaR
######################################################

    fig = go.Figure()

    fig.add_trace(

    go.Scatter(

        x=df["MÊS"],
        y=retornos,

        mode="lines",

        name="Retornos",

        line=dict(color="black")

    )

    )

######################################################
# VaR Histórico
######################################################

    fig.add_hline(

    y=var_hist,

    line_color="red",
    line_dash="dash",

    annotation_text="VaR Histórico"

    )

######################################################
# CVaR Histórico
######################################################

    fig.add_hline(

    y=cvar_hist,

    line_color="red",
    line_dash="dot",

    annotation_text="CVaR Histórico"

    )

######################################################
# VaR Normal
######################################################

    fig.add_hline(

    y=var_normal,

    line_color="blue",
    line_dash="dash",

    annotation_text="VaR Normal"

    )

######################################################
# CVaR Normal
######################################################

    fig.add_hline(

    y=cvar_normal,

    line_color="blue",
    line_dash="dot",

    annotation_text="CVaR Normal"

    )

######################################################
# VaR Student-t
######################################################

    fig.add_hline(

    y=var_student,

    line_color="green",
    line_dash="dash",

    annotation_text="VaR Student-t"

    )

######################################################
# CVaR Student-t por simulação
######################################################

    fig.add_hline(

    y=cvar_student,

    line_color="green",
    line_dash="dot",

    annotation_text="CVaR Student-t"

    )

######################################################

    fig.update_layout(

    title="Comparação entre VaR e CVaR",

    xaxis_title="Data",

    yaxis_title="Retorno",

    template="plotly_white",

    height=650

    )

    st.plotly_chart(
    fig,
    use_container_width=True
    )

######################################################
# HISTOGRAMA - VaR x CVaR
######################################################

    fig2 = go.Figure()

    fig2.add_trace(

    go.Histogram(

        x=retornos,

        nbinsx=60,

        name="Retornos",

        opacity=0.75

    )

    )

######################################################
# VaR Histórico
######################################################

    fig2.add_vline(

    x=var_hist,

    line_color="red",
    line_dash="dash",

    annotation_text="VaR Hist"

    )

######################################################
# CVaR Histórico
######################################################

    fig2.add_vline(

    x=cvar_hist,

    line_color="red",
    line_dash="dot",

    annotation_text="CVaR Hist"

    )

######################################################
# VaR Normal
######################################################

    fig2.add_vline(

    x=var_normal,

    line_color="blue",
    line_dash="dash",

    annotation_text="VaR Normal"

    )

######################################################
# CVaR Normal
######################################################

    fig2.add_vline(

    x=cvar_normal,

    line_color="blue",
    line_dash="dot",

    annotation_text="CVaR Normal"

    )

######################################################
# VaR Student-t
######################################################

    fig2.add_vline(

    x=var_student,

    line_color="green",
    line_dash="dash",

    annotation_text="VaR Student-t"

    )

######################################################
# CVaR Student-t
######################################################

    fig2.add_vline(

    x=cvar_student,

    line_color="green",
    line_dash="dot",

    annotation_text="CVaR Student-t"

    )

######################################################

    fig2.update_layout(

    title="Distribuição dos Retornos: VaR e CVaR",

    template="plotly_white",

    bargap=0.05,

    height=600

    )

    st.plotly_chart(

    fig2,

    use_container_width=True

    )

##########################################################
# ABA EVT
##########################################################

with aba6:

    st.header("Extreme Value Theory (EVT)")

    st.markdown(
    """
    A abordagem Peaks Over Threshold (POT) utiliza a
    Generalized Pareto Distribution (GPD) para modelar
    os eventos extremos das perdas nos preços dos combustíveis.
    """
    )

    ######################################################
    # PERDAS
    ######################################################

    perdas = -retornos.dropna()

    ######################################################
    # THRESHOLD
    ######################################################

    percentil = st.selectbox(
        "Percentil do Threshold",
        [0.90, 0.95, 0.975, 0.99],
        index=0
    )

    threshold = np.quantile(
        perdas,
        percentil
    )

    ######################################################
    # EXCESSOS
    ######################################################

    excessos = perdas[perdas > threshold] - threshold

    n = len(perdas)
    nu = len(excessos)

    proporcao = nu / n

    ######################################################
    # MÉTRICAS
    ######################################################

    c1, c2, c3 = st.columns(3)

    c1.metric(
        "Threshold",
        f"{threshold:.2%}"
    )

    c2.metric(
        "Excedências",
        f"{nu}"
    )

    c3.metric(
        "Proporção de excedências",
        f"{proporcao:.2%}"
    )
    
######################################################
# AJUSTE DA GPD
######################################################

    xi, loc, beta = genpareto.fit(
    excessos,
    floc=0
    )

    c1, c2 = st.columns(2)

    c1.metric(
    "Shape (ξ)",
    f"{xi:.4f}"
    )   

    c2.metric(
    "Scale (β)",
    f"{beta:.4f}"
    )

    def calcular_var_evt(
        data,
        threshold,
        xi,
        beta,
        confidence
    ):

     n = len(data)

     nu = np.sum(
        data > threshold
    )

     if abs(xi) > 1e-8:

        var = threshold + (
            beta / xi
        ) * (
            (
                (n / nu) *
                (1 - confidence)
            ) ** (-xi)
            - 1
        )

     else:

            var = threshold - (
            beta *
            np.log(
                (n / nu) *
                (1 - confidence)
            )
        )

     return var

    # O quantil solicitado deve estar na cauda modelada pela GPD.
    if proporcao < 1 - confianca - 1e-12:
        st.warning("O nível de confiança escolhido está abaixo da cauda estimada. "
                   "Escolha um threshold menor para obter um VaR EVT válido.")
        var_evt = np.nan
    else:
        var_evt = calcular_var_evt(
            perdas, threshold, xi, beta, confianca
        )

    perda_evt = var_evt * capital

    def calcular_cvar_evt(
    var,
    threshold,
    xi,
    beta
    ):

        if not np.isfinite(var):
            return np.nan

        if xi >= 1:

            return np.inf

        return (
        var +
        beta -
        xi * threshold
        ) / (1 - xi)

    cvar_evt = calcular_cvar_evt(
    var_evt,
    threshold,
    xi,
    beta
    )

    perda_cvar_evt = cvar_evt * capital

######################################################
# RESULTADOS EVT
######################################################

    st.subheader("Resultados de Risco Extremo")

    c1, c2 = st.columns(2)

    c1.metric(
    "VaR EVT",
    f"{var_evt:.2%}"
    )

    c2.metric(
    "CVaR EVT",
    f"{cvar_evt:.2%}"
)

    c3, c4 = st.columns(2)

    c3.metric(
    "VaR EVT (R$)",
    f"R$ {perda_evt:,.2f}"
    )

    c4.metric(
    "CVaR EVT (R$)",
    f"R$ {perda_cvar_evt:,.2f}"
    )

#######################################################
# GRÁFICO DA DISTRIBUIÇÃO DOS EXCESSOS E GPD AJUSTADA
#######################################################


    x = np.linspace(
    0,
    excessos.max(),
    300
    )

    gpd_pdf = genpareto.pdf(
    x,
    c=xi,
    loc=0,
    scale=beta
    )

    fig = go.Figure()

    fig.add_trace(
        go.Histogram(
            x=excessos,
            histnorm="probability density",
            nbinsx=15,
            name="Excessos",
            opacity=0.7
        )
    )

    fig.add_trace(
        go.Scatter(
            x=x,
            y=gpd_pdf,
            mode="lines",
            name="GPD ajustada"
        )
    )

    fig.update_layout(
        title="Distribuição dos Excessos e GPD Ajustada",
        xaxis_title="Excesso acima do threshold",
        yaxis_title="Densidade",
        template="plotly_white"
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    def mean_excess(data, thresholds):

        valores = []

        for u in thresholds:

            excessos = data[data > u] - u

            if len(excessos) > 0:

                valores.append(
                excessos.mean()
                )

            else:

                valores.append(np.nan)

        return np.array(valores)

    thresholds = np.quantile(
        perdas,
        np.linspace(0.80, 0.99, 100)
    )   

    me = mean_excess(
        perdas.values,
        thresholds
    )

    fig = go.Figure()

    fig.add_trace(
        go.Scatter(
            x=thresholds,
            y=me,
            mode="lines+markers",
            name="Mean Excess"
        )
    )

    fig.add_vline(
        x=threshold,
        line_dash="dash",
        annotation_text=f"Threshold {percentil:.1%}"
    )

    fig.update_layout(
        title="Mean Excess Plot",
        xaxis_title="Threshold",
        yaxis_title="Mean Excess",
        template="plotly_white"
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

######################################################
# QQ PLOT - GPD
######################################################

    excessos_ordenados = np.sort(excessos)

    n_excessos = len(excessos_ordenados)

    probabilidades = (
        np.arange(1, n_excessos + 1)
        - 0.5
    ) / n_excessos

    quantis_teoricos = genpareto.ppf(
        probabilidades,
        c=xi,
        loc=0,
        scale=beta
    )

    fig = go.Figure()

    fig.add_trace(
        go.Scatter(
            x=quantis_teoricos,
            y=excessos_ordenados,
            mode="markers",
            name="Excessos"
        )
    )

# Linha de referência
    minimo = min(
        quantis_teoricos.min(),
        excessos_ordenados.min()
    )

    maximo = max(
        quantis_teoricos.max(),
        excessos_ordenados.max()
    )

    fig.add_trace(
        go.Scatter(
            x=[minimo, maximo],
            y=[minimo, maximo],
            mode="lines",
            name="45°"
        )
    )

    fig.update_layout(
        title="QQ Plot — GPD",
        xaxis_title="Quantis Teóricos",
        yaxis_title="Quantis Observados",
        template="plotly_white"
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )


#######################################################
# Estabilidade do parametro (ξ)
########################################################

    percentis_evt = [
        0.90,
        0.925,
        0.95,
        0.975,
        0.99
    ]

    thresholds_evt = np.quantile(
        perdas,
        percentis_evt
    )

    xis = []
    betas = []
    n_excessos_evt = []

    for u in thresholds_evt:

        excessos_u = perdas[perdas > u] - u

        n_excessos_evt.append(
            len(excessos_u)
        )

        if len(excessos_u) >= 10:

            xi_u, loc_u, beta_u = genpareto.fit(
                excessos_u,
                floc=0
            )

            xis.append(xi_u)
            betas.append(beta_u)

        else:

            xis.append(np.nan)
            betas.append(np.nan)

    fig = go.Figure()

    fig.add_trace(
        go.Scatter(
            x=percentis_evt,
            y=xis,
            mode="lines+markers",
            name="Shape (ξ)"
        )
    )

    fig.add_hline(
        y=0,
        line_dash="dash",
        annotation_text="ξ = 0"
    )

    fig.add_vline(
        x=percentil,
        line_dash="dash",
        annotation_text=f"Threshold {percentil:.1%}"
    )

    fig.update_layout(
        title="Estabilidade do Parâmetro de Forma ξ",
        xaxis_title="Percentil do Threshold",
        yaxis_title="Shape (ξ)",
        template="plotly_white"
    )

    fig.update_xaxes(
        tickformat=".1%"
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    resultado_xi = pd.DataFrame({
        "Threshold": percentis_evt,
        "ξ": xis,
        "β": betas,
        "Excedências": n_excessos_evt
    })

    resultado_xi["Threshold"] = resultado_xi["Threshold"].map(
        lambda x: f"{x:.1%}"
    )

    resultado_xi["ξ"] = resultado_xi["ξ"].map(
        lambda x: f"{x:.4f}" if pd.notna(x) else "—"
    )

    resultado_xi["β"] = resultado_xi["β"].map(
        lambda x: f"{x:.4f}" if pd.notna(x) else "—"
    )

    st.dataframe(
        resultado_xi,
        use_container_width=True,
        hide_index=True
    )

#######################################################
# HILL ANALYSIS
#######################################################

    perdas_hill = np.sort(
        perdas.values
    )[::-1]

    n_hill = len(perdas_hill)

# Valores de k utilizados na análise
    k_values = np.arange(
        5,
        min(100, n_hill // 2)
    )

    hill_alpha = []

    for k in k_values:

    # Maiores k perdas
        extremos = perdas_hill[:k]

    # Threshold correspondente
        x_k = perdas_hill[k]

    # Estimador de Hill
        alpha_hat = k / np.sum(
            np.log(extremos / x_k)
        )

        hill_alpha.append(alpha_hat)

    hill_alpha = np.array(
        hill_alpha
    )

#######################################################
# GRÁFICO HILL
#######################################################

    fig = go.Figure()

    fig.add_trace(
        go.Scatter(
            x=k_values,
            y=hill_alpha,
            mode="lines+markers",
            name="Hill estimator"
        )
    )

    fig.update_layout(
        title="Hill Analysis — Índice de Cauda",
        xaxis_title="Número de observações extremas (k)",
        yaxis_title="Índice de cauda (α)",
        template="plotly_white"
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

#######################################################
# RELAÇÃO COM O PARÂMETRO ξ
#######################################################

    xi_hill = 1 / hill_alpha

    fig = go.Figure()

    fig.add_trace(
        go.Scatter(
            x=k_values,
            y=xi_hill,
            mode="lines+markers",
            name="ξ = 1/α"
        )
    )


    fig.add_hline(
        y=0,
        line_dash="dash",
        annotation_text="ξ = 0"
    )

    fig.update_layout(
        title="Hill Analysis — Parâmetro de Forma ξ",
        xaxis_title="Número de observações extremas (k)",
        yaxis_title="ξ",
        template="plotly_white"
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

##########################################################
# ABA BACKTESTING - VaR OUT-OF-SAMPLE
##########################################################

# Os quatro modelos usam a mesma convenção: VaR como quantil
# inferior dos retornos. Na EVT, modelamos perdas e invertemos o sinal.

@st.cache_data(show_spinner=False)
def prever_var_rolling(serie, janela, confianca, percentil_evt):
    alpha = 1 - confianca
    modelos = ["Histórico", "Normal", "Student-t", "EVT"]
    previsoes = pd.DataFrame(np.nan, index=serie.index[janela:],
                             columns=modelos)
    excedencias = pd.Series(np.nan, index=previsoes.index)
    valores = serie.to_numpy(dtype=float)

    for i in range(janela, len(serie)):
        # A observação i NÃO faz parte da janela de estimação.
        treino = valores[i-janela:i]
        treino = treino[np.isfinite(treino)]
        if len(treino) < max(30, int(np.ceil(0.8 * janela))):
            continue

        data = serie.index[i]
        previsoes.loc[data, "Histórico"] = np.quantile(treino, alpha)
        media_t = np.mean(treino)
        desvio_t = np.std(treino, ddof=1)
        previsoes.loc[data, "Normal"] = norm.ppf(
            alpha, loc=media_t, scale=desvio_t
        ) if desvio_t > 0 else media_t

        # Student-t: reestimação dos parâmetros em cada janela.
        if desvio_t > 0:
            try:
                gl, loc_t, escala_t = t.fit(treino)
                if np.isfinite([gl, loc_t, escala_t]).all() and gl > 0 and escala_t > 0:
                    previsoes.loc[data, "Student-t"] = t.ppf(
                        alpha, gl, loc=loc_t, scale=escala_t
                    )
            except (ValueError, RuntimeError, FloatingPointError, OverflowError):
                pass

        # EVT/POT: threshold, excessos e parâmetros exclusivamente
        # da janela de estimação. O número mínimo de excedências
        # é uma regra operacional, não garantia de precisão.
        perdas_t = -treino
        u = np.quantile(perdas_t, percentil_evt)
        excessos_t = perdas_t[perdas_t > u] - u
        nu = len(excessos_t)
        excedencias.loc[data] = nu
        p_u = nu / len(treino)

        if nu < 10 or p_u < alpha - 1e-12:
            continue

        try:
            xi_t, _, beta_t = genpareto.fit(excessos_t, floc=0)
            if not np.isfinite([xi_t, beta_t]).all() or beta_t <= 0:
                continue
            # P(L > VaR) = P(L > u) * P(L - u > VaR - u | L > u).
            var_perda = u + genpareto.isf(
                min(1.0, alpha / p_u), c=xi_t, loc=0, scale=beta_t
            )
            if np.isfinite(var_perda):
                previsoes.loc[data, "EVT"] = -var_perda
        except (ValueError, RuntimeError, FloatingPointError, OverflowError):
            pass

    previsoes = previsoes.replace([np.inf, -np.inf], np.nan)
    return previsoes, excedencias


def log_verossimilhanca_bernoulli(n0, n1, prob):
    # xlogy(0, 0) = 0: evita 0 * log(0) quando não há violações.
    return xlogy(n0, 1 - prob) + xlogy(n1, prob)


def teste_kupiec(violacoes, alpha):
    """LR de cobertura incondicional (UC), com 1 grau de liberdade."""
    validas = np.asarray(violacoes, dtype=float)
    validas = validas[np.isfinite(validas)]
    n = len(validas)
    if n == 0:
        return np.nan, np.nan

    n1 = int(validas.sum())
    n0 = n - n1
    p_obs = n1 / n

    log_h0 = log_verossimilhanca_bernoulli(n0, n1, alpha)
    log_h1 = log_verossimilhanca_bernoulli(n0, n1, p_obs)
    lr_uc = max(0.0, 2 * (log_h1 - log_h0))
    return lr_uc, chi2.sf(lr_uc, df=1)


def teste_christoffersen(violacoes):
    """LR de independência (IND), com 1 grau de liberdade."""
    v = np.asarray(violacoes, dtype=float)
    anterior, atual = v[:-1], v[1:]

    # Pares separados por meses sem previsão/realização não são
    # transições consecutivas e não devem ser contados.
    validos = np.isfinite(anterior) & np.isfinite(atual)
    anterior, atual = anterior[validos], atual[validos]

    n00 = np.sum((anterior == 0) & (atual == 0))
    n01 = np.sum((anterior == 0) & (atual == 1))
    n10 = np.sum((anterior == 1) & (atual == 0))
    n11 = np.sum((anterior == 1) & (atual == 1))

    # Se um estado anterior nunca apareceu, não é possível estimar
    # de forma informativa as duas probabilidades condicionais.
    if n00 + n01 == 0 or n10 + n11 == 0:
        return np.nan, np.nan

    pi_01 = n01 / (n00 + n01)
    pi_11 = n11 / (n10 + n11)
    pi = (n01 + n11) / (n00 + n01 + n10 + n11)

    log_h0 = log_verossimilhanca_bernoulli(n00 + n10, n01 + n11, pi)
    log_h1 = (log_verossimilhanca_bernoulli(n00, n01, pi_01)
              + log_verossimilhanca_bernoulli(n10, n11, pi_11))
    lr_ind = max(0.0, 2 * (log_h1 - log_h0))
    return lr_ind, chi2.sf(lr_ind, df=1)


def resumir_backtesting(realizado, previsoes, confianca):
    alpha = 1 - confianca
    resultados = []
    # Comparação em uma amostra comum a todos os modelos, quando
    # solicitada na interface; dados inválidos permanecem NaN.
    violacoes = pd.DataFrame(index=previsoes.index)
    for modelo in previsoes.columns:
        validos = realizado.notna() & previsoes[modelo].notna()
        v = (realizado < previsoes[modelo]).astype(float).where(validos)
        violacoes[modelo] = v
        n = int(v.count())
        n1 = int(v.sum())
        lr_uc, p_uc = teste_kupiec(v, alpha)
        lr_ind, p_ind = teste_christoffersen(v)
        lr_cc = lr_uc + lr_ind
        p_cc = chi2.sf(lr_cc, df=2) if np.isfinite(lr_cc) else np.nan

        resultados.append({
            "Modelo": modelo,
            "Previsões": n,
            "Violações esperadas": n * alpha,
            "Violações observadas": n1,
            "Taxa observada": n1 / n if n else np.nan,
            "LR UC": lr_uc,
            "p Kupiec": p_uc,
            "LR IND": lr_ind,
            "p Independência": p_ind,
            "LR CC": lr_cc,
            "p Cobertura condicional": p_cc
        })

    return pd.DataFrame(resultados), violacoes


with aba7:
    st.header("Backtesting do VaR — Out-of-Sample")
    st.markdown("""
    Previsões mensais um passo à frente, com janela móvel de tamanho fixo.
    Cada modelo é reestimado usando apenas a informação disponível até o
    mês anterior ao mês previsto.
    """)

    # A frequência da ANP é mensal. Retornos que atravessam lacunas
    # não representam um horizonte mensal e ficam indisponíveis.
    meses = df["MÊS"].dt.to_period("M")
    if meses.duplicated().any():
        st.error("Há meses duplicados para o combustível/estado. "
                 "Verifique a base antes de realizar o backtesting.")
    else:
        serie_mensal = pd.Series(df["RETORNO"].to_numpy(),
                                 index=pd.PeriodIndex(meses)).sort_index()
        serie_mensal = serie_mensal.reindex(
            pd.period_range(serie_mensal.index.min(),
                            serie_mensal.index.max(), freq="M")
        )
        ausentes = serie_mensal.isna()
        serie_mensal = serie_mensal.mask(ausentes.shift(1, fill_value=False))
        serie_mensal.index = serie_mensal.index.to_timestamp()
        serie_mensal.name = "Retorno realizado"

        max_janela = len(serie_mensal) - 30
        if max_janela < 60:
            st.warning("São necessários pelo menos 90 meses para este backtesting "
                       "(janela mínima de 60 e 30 meses de avaliação).")
        else:
            janela = st.slider("Janela de estimação (meses)",
                               min_value=60, max_value=max_janela,
                               value=min(120, max_janela), step=1)
            # O percentil deve ficar abaixo do quantil de perda desejado.
            opcoes_threshold = [q for q in [0.80, 0.85, 0.90, 0.95, 0.975]
                                 if q < confianca]
            percentil_bt = st.selectbox(
                "Percentil do threshold — EVT no backtesting",
                opcoes_threshold, index=opcoes_threshold.index(0.90),
                format_func=lambda q: f"{q:.1%}"
            )
            significancia = st.selectbox("Nível de significância dos testes",
                                        [0.01, 0.05, 0.10], index=1,
                                        format_func=lambda q: f"{q:.0%}")
            amostra_comum = st.checkbox(
                "Comparar todos os modelos na mesma amostra válida", value=False,
                help="Se marcada, um mês só entra na avaliação quando todos os "
                     "modelos possuem previsão válida e há retorno realizado."
            )
            n_prev = len(serie_mensal) - janela
            st.caption(f"Até {n_prev} previsões fora da amostra. "
                       f"Violações esperadas sem faltantes: "
                       f"{n_prev * (1 - confianca):.2f}. "
                       "O EVT exige pelo menos 10 excedências por janela. "
                       "Fixe o threshold antes de avaliar o desempenho.")

            if st.checkbox("Executar backtesting", key="executar_backtest"):
                with st.spinner("Reestimando os quatro modelos..."):
                    previsoes, excedencias = prever_var_rolling(
                        serie_mensal, janela, confianca, percentil_bt
                    )

                realizado = serie_mensal.reindex(previsoes.index)
                if amostra_comum:
                    comuns = realizado.notna() & previsoes.notna().all(axis=1)
                    previsoes = previsoes.where(comuns, axis=0)

                resumo, violacoes = resumir_backtesting(
                    realizado, previsoes, confianca
                )

                st.subheader("Testes de cobertura e independência")
                st.dataframe(
                    resumo.style.format({
                        "Violações esperadas": "{:.2f}",
                        "Taxa observada": "{:.2%}",
                        "LR UC": "{:.4f}", "p Kupiec": "{:.4f}",
                        "LR IND": "{:.4f}", "p Independência": "{:.4f}",
                        "LR CC": "{:.4f}", "p Cobertura condicional": "{:.4f}"
                    }, na_rep="—"),
                    use_container_width=True, hide_index=True
                )

                def decisao(p):
                    if pd.isna(p):
                        return "Não avaliável"
                    return "Rejeita H₀" if p < significancia else "Não rejeita H₀"

                decisoes = resumo[["Modelo"]].copy()
                for coluna, rotulo in [
                    ("p Kupiec", "Kupiec — cobertura"),
                    ("p Independência", "Christoffersen — independência"),
                    ("p Cobertura condicional", "Christoffersen — cobertura condicional")
                ]:
                    decisoes[rotulo] = resumo[coluna].map(decisao)

                st.dataframe(decisoes, use_container_width=True, hide_index=True)
                st.caption("H₀ (Kupiec): frequência de violações = 1 − confiança. "
                           "H₀ (IND): independência de primeira ordem das violações. "
                           "H₀ (CC): cobertura e independência conjuntas. "
                           "Não rejeitar H₀ não comprova a validade do modelo.")

                if (resumo["Violações esperadas"] < 5).any():
                    st.warning("Poucas violações esperadas: a aproximação qui-quadrado "
                               "e o poder dos testes podem ser limitados, especialmente "
                               "para um VaR mensal de 99%.")
                if resumo["p Independência"].isna().any():
                    st.info("O teste de independência e a cobertura condicional "
                            "não são reportados quando não há transições a partir "
                            "dos dois estados necessários.")
                if (resumo["Previsões"] < n_prev).any():
                    st.info("Meses com dados ou previsões indisponíveis não entram "
                            "no teste de cobertura e interrompem as transições. "
                            "Confira o número efetivo de previsões de cada modelo.")

                modelo_bt = st.selectbox("Modelo para visualizar", list(previsoes.columns))
                v = violacoes[modelo_bt]
                fig_bt = go.Figure()
                fig_bt.add_trace(go.Scatter(
                    x=realizado.index, y=realizado, name="Retorno realizado",
                    mode="lines", line=dict(color="#334155")
                ))
                fig_bt.add_trace(go.Scatter(
                    x=previsoes.index, y=previsoes[modelo_bt],
                    name=f"VaR {modelo_bt}", mode="lines",
                    line=dict(color="#2563eb", dash="dash")
                ))
                hits = realizado[v == 1]
                fig_bt.add_trace(go.Scatter(
                    x=hits.index, y=hits, name="Violação do VaR",
                    mode="markers", marker=dict(color="#dc2626", size=9)
                ))
                fig_bt.update_layout(
                    title="Retornos observados e previsões mensais do VaR",
                    xaxis_title="Mês", yaxis_title="Retorno",
                    template="plotly_white", height=530
                )
                fig_bt.update_yaxes(tickformat=".1%")
                st.plotly_chart(fig_bt, use_container_width=True)

                detalhes = pd.concat([
                    realizado, previsoes.add_prefix("VaR "),
                    violacoes.add_prefix("Violação "),
                    excedencias.rename("Excedências EVT")
                ], axis=1)
                detalhes.index.name = "Mês"
                st.download_button(
                    "Baixar previsões e violações (CSV)",
                    detalhes.to_csv().encode("utf-8-sig"),
                    file_name="backtesting_var_mensal.csv", mime="text/csv"
                )
