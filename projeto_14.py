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
from scipy.stats import genpareto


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

aba1,aba2,aba3,aba4, aba5, aba6 = st.tabs(

[
"Dashboard",
"Preço",
"Retornos",
"VaR",
"CVaR",
"EVT"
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
        index=1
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

            var = threshold + (
            beta *
            np.log(
                (n / nu) *
                (1 - confidence)
            )
        )

     return var

    var_evt = calcular_var_evt(
    perdas,
    threshold,
    xi,
    beta,
    confianca
    )

    perda_evt = var_evt * capital

    def calcular_cvar_evt(
    var,
    threshold,
    xi,
    beta
    ):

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
        x=0.95,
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