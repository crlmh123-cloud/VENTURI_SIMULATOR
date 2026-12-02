
import streamlit as st
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

# =====================================================
# VENTURI SIMULATOR
# Continuidad - Bernoulli - Perdidas de carga
# =====================================================

st.set_page_config(
    page_title="Venturi Simulator",
    page_icon="💧",
    layout="wide"
)

# ---------------- ESTILO ----------------

st.markdown("""
<style>
.main {
    background-color: #F4F7FB;
}
h1 {
    color: #123B5D;
}
h2, h3 {
    color: #205B83;
}
.metric-card {
    background: white;
    padding: 16px;
    border-radius: 12px;
}
</style>
""", unsafe_allow_html=True)

# ---------------- FUNCIONES ----------------

def area(d):
    return np.pi * d**2 / 4


def reynolds(rho, velocity, diameter, mu):
    return rho * velocity * diameter / mu


def friction_factor(Re, roughness, D):

    if Re <= 0:
        return 0.0

    if Re < 2300:
        return 64 / Re

    # Correlacion de Haaland
    f_turb = (
        -1.8 * np.log10(
            (roughness / (3.7 * D))**1.11
            + 6.9 / Re
        )
    )**-2

    # Aproximacion para zona de transicion
    if Re < 4000:
        f_lam = 64 / 2300
        alpha = (Re - 2300) / (4000 - 2300)
        return (1-alpha)*f_lam + alpha*f_turb

    return f_turb


def geometry(x, D1, D2):

    D = np.zeros_like(x)

    for i, pos in enumerate(x):

        if pos < 0.35:
            t = pos / 0.35
            D[i] = D2 + (D1-D2) * (
                1 + np.cos(np.pi*t)
            ) / 2

        elif pos < 0.65:
            D[i] = D2

        else:
            t = (pos-0.65)/0.35
            D[i] = D2 + (D1-D2) * (
                1 - np.cos(np.pi*t)
            ) / 2

    return D


def simulate(
    D1, D2, L, Q, rho, mu,
    roughness, P1, K, model
):

    n = 500

    x_rel = np.linspace(0, 1, n)
    x = x_rel * L

    D = geometry(x_rel, D1, D2)
    A = area(D)

    V = Q / A

    Re = reynolds(rho, V, D, mu)

    f = np.array([
        friction_factor(Re[i], roughness, D[i])
        for i in range(n)
    ])

    # Modelo ideal: sin perdidas
    if model == "Ideal":
        h_f = np.zeros(n)
        h_minor = np.zeros(n)

    else:
        # Integracion numerica de Darcy-Weisbach
        gradient = f / D * V**2 / (2 * 9.81)

        h_f = np.zeros(n)

        dx = np.diff(x)

        h_f[1:] = np.cumsum(
            (gradient[:-1] + gradient[1:]) / 2 * dx
        )

        # K equivalente de perdidas localizadas.
        # Se distribuye proporcionalmente para visualizar
        # el perfil acumulado de energia.
        V_ref = Q / area(D2)

        h_minor_total = K * V_ref**2 / (2*9.81)

        h_minor = x_rel * h_minor_total

    h_loss = h_f + h_minor

    V1 = Q / area(D1)

    # Bernoulli con perdida acumulada
    P = P1 + 0.5*rho*(V1**2 - V**2) - rho*9.81*h_loss

    # Energia mecanica por unidad de volumen
    E = P + 0.5*rho*V**2

    # Energia total incluyendo perdida acumulada
    E_corrected = E + rho*9.81*h_loss

    return {
        "x": x_rel,
        "distance": x,
        "D": D,
        "A": A,
        "V": V,
        "Re": Re,
        "f": f,
        "P": P,
        "E": E,
        "E_corrected": E_corrected,
        "h_loss": h_loss,
        "h_f": h_f,
        "h_minor": h_minor
    }


# ---------------- ENCABEZADO ----------------

st.title("💧 VENTURI SIMULATOR")

st.markdown("""
### Análisis de la ecuación de continuidad y el principio de Bernoulli

Simulador computacional de mecánica de fluidos.
Modelo ideal y modelo real aproximado con pérdidas de carga.
""")

st.divider()

# ---------------- MENU LATERAL ----------------

st.sidebar.title("⚙️ Configuración")

st.sidebar.subheader("1. Geometría")

D1_mm = st.sidebar.number_input(
    "Diámetro de entrada (mm)",
    min_value=10.0,
    max_value=500.0,
    value=50.0
)

D2_mm = st.sidebar.number_input(
    "Diámetro de garganta (mm)",
    min_value=5.0,
    max_value=490.0,
    value=25.0
)

L = st.sidebar.number_input(
    "Longitud total (m)",
    min_value=0.1,
    max_value=20.0,
    value=1.0
)

st.sidebar.subheader("2. Fluido")

fluid = st.sidebar.selectbox(
    "Seleccionar fluido",
    ["Agua", "Aceite", "Aire", "Personalizado"]
)

properties = {
    "Agua": (998.2, 0.001002),
    "Aceite": (900.0, 0.05),
    "Aire": (1.204, 1.81e-5)
}

if fluid == "Personalizado":

    rho = st.sidebar.number_input(
        "Densidad (kg/m3)",
        min_value=0.01,
        value=1000.0
    )

    mu = st.sidebar.number_input(
        "Viscosidad dinamica (Pa.s)",
        min_value=1e-7,
        value=0.001
    )

else:
    rho, mu = properties[fluid]

st.sidebar.subheader("3. Condiciones de flujo")

Q_m3h = st.sidebar.number_input(
    "Caudal (m3/h)",
    min_value=0.001,
    max_value=10000.0,
    value=3.6
)

P1_kPa = st.sidebar.number_input(
    "Presion inicial (kPa)",
    min_value=0.0,
    value=200.0
)

roughness_mm = st.sidebar.number_input(
    "Rugosidad absoluta (mm)",
    min_value=0.0,
    value=0.0015
)

K = st.sidebar.number_input(
    "Coeficiente equivalente de perdidas K",
    min_value=0.0,
    value=0.2
)

model = st.sidebar.radio(
    "Modelo de simulacion",
    ["Ideal", "Real"]
)

# ---------------- CONVERSION ----------------

D1 = D1_mm / 1000
D2 = D2_mm / 1000
Q = Q_m3h / 3600
P1 = P1_kPa * 1000
roughness = roughness_mm / 1000

# ---------------- VALIDACION ----------------

if D2 >= D1:
    st.error("El diametro de garganta debe ser menor que el de entrada.")
    st.stop()

if D1 <= 0 or D2 <= 0 or Q <= 0 or rho <= 0 or mu <= 0:
    st.error("Todos los parametros deben ser positivos.")
    st.stop()

# ---------------- SIMULACION ----------------

result = simulate(
    D1, D2, L, Q, rho, mu,
    roughness, P1, K, model
)

A1 = area(D1)
A2 = area(D2)

V1 = Q / A1
V2 = Q / A2

P2 = result["P"][np.argmin(
    abs(result["D"] - D2)
)]

Re1 = reynolds(rho, V1, D1, mu)
Re2 = reynolds(rho, V2, D2, mu)

h_total = result["h_loss"][-1]

# ---------------- INDICADORES ----------------

st.subheader("📊 Resultados principales")

c1, c2, c3, c4 = st.columns(4)

c1.metric(
    "Caudal",
    f"{Q*3600:.3f} m³/h"
)

c2.metric(
    "Velocidad entrada",
    f"{V1:.3f} m/s"
)

c3.metric(
    "Velocidad garganta",
    f"{V2:.3f} m/s"
)

c4.metric(
    "Presión garganta",
    f"{P2/1000:.2f} kPa"
)

c1, c2, c3, c4 = st.columns(4)

c1.metric("Reynolds entrada", f"{Re1:.0f}")
c2.metric("Reynolds garganta", f"{Re2:.0f}")
c3.metric("Perdida de carga", f"{h_total:.5f} m")
c4.metric("Diferencia de presion", f"{(P1-P2)/1000:.3f} kPa")

st.divider()

# ---------------- PESTANAS ----------------

tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "Geometria",
    "Continuidad",
    "Bernoulli",
    "Modelo real",
    "Datos"
])

# ---------------- GEOMETRIA ----------------

with tab1:

    st.subheader("Representacion del tubo Venturi")

    fig = go.Figure()

    x = result["x"]
    D = result["D"]

    fig.add_trace(go.Scatter(
        x=x,
        y=D/2,
        mode="lines",
        line=dict(color="#1485C5", width=3),
        name="Pared superior"
    ))

    fig.add_trace(go.Scatter(
        x=x,
        y=-D/2,
        mode="lines",
        fill="tonexty",
        fillcolor="rgba(30,150,220,0.18)",
        line=dict(color="#1485C5", width=3),
        name="Pared inferior"
    ))

    fig.update_layout(
        title="Geometria longitudinal del Venturi",
        xaxis_title="Posicion relativa",
        yaxis_title="Radio (m)",
        template="plotly_white",
        height=420
    )

    st.plotly_chart(fig, use_container_width=True)

    st.info(
        "La geometria se representa de forma esquematica. "
        "No constituye un modelo CAD ni CFD."
    )

# ---------------- CONTINUIDAD ----------------

with tab2:

    st.subheader("Verificacion de continuidad")

    df_cont = pd.DataFrame({
        "Seccion": ["Entrada", "Garganta"],
        "Area (m2)": [A1, A2],
        "Velocidad (m/s)": [V1, V2],
        "Caudal (m3/s)": [A1*V1, A2*V2]
    })

    st.dataframe(df_cont, use_container_width=True)

    fig = go.Figure()

    fig.add_trace(go.Scatter(
        x=x,
        y=result["V"],
        mode="lines",
        name="Velocidad",
        line=dict(color="blue", width=3)
    ))

    fig.update_layout(
        title="Velocidad del fluido",
        xaxis_title="Posicion relativa",
        yaxis_title="Velocidad (m/s)",
        template="plotly_white"
    )

    st.plotly_chart(fig, use_container_width=True)

    st.success(
        f"Continuidad verificada: Q = {Q:.7f} m3/s"
    )

# ---------------- BERNOULLI ----------------

with tab3:

    st.subheader("Principio de Bernoulli")

    fig = go.Figure()

    fig.add_trace(go.Scatter(
        x=x,
        y=result["P"]/1000,
        mode="lines",
        name="Presion estatica",
        line=dict(color="red", width=3)
    ))

    fig.add_trace(go.Scatter(
        x=x,
        y=0.5*rho*result["V"]**2/1000,
        mode="lines",
        name="Energia cinetica",
        line=dict(color="blue", width=3)
    ))

    fig.add_trace(go.Scatter(
        x=x,
        y=result["E"]/1000,
        mode="lines",
        name="Energia mecanica",
        line=dict(color="green", width=3)
    ))

    fig.update_layout(
        title="Distribucion de energia",
        xaxis_title="Posicion relativa",
        yaxis_title="Energia por unidad de volumen (kPa)",
        template="plotly_white"
    )

    st.plotly_chart(fig, use_container_width=True)

    st.markdown(
        f"**Presion de entrada:** {P1/1000:.3f} kPa"
    )

    st.markdown(
        f"**Presion en garganta:** {P2/1000:.3f} kPa"
    )

# ---------------- MODELO REAL ----------------

with tab4:

    st.subheader("Analisis de perdidas de carga")

    fig = go.Figure()

    fig.add_trace(go.Scatter(
        x=x,
        y=result["h_f"],
        mode="lines",
        name="Perdidas por friccion"
    ))

    fig.add_trace(go.Scatter(
        x=x,
        y=result["h_minor"],
        mode="lines",
        name="Perdidas localizadas"
    ))

    fig.add_trace(go.Scatter(
        x=x,
        y=result["h_loss"],
        mode="lines",
        name="Perdida acumulada",
        line=dict(width=3)
    ))

    fig.update_layout(
        title="Perdida de carga acumulada",
        xaxis_title="Posicion relativa",
        yaxis_title="Altura de perdida (m)",
        template="plotly_white"
    )

    st.plotly_chart(fig, use_container_width=True)

    st.write(
        f"Factor de friccion inicial: "
        f"{result['f'][0]:.5f}"
    )

    st.write(
        f"Factor de friccion en garganta: "
        f"{result['f'][np.argmin(abs(result['D']-D2))]:.5f}"
    )

    st.write(
        f"Perdida total: {h_total:.6f} m"
    )

    st.warning(
        "El coeficiente K representa una aproximacion equivalente "
        "de las perdidas localizadas. El perfil de distribucion "
        "es ilustrativo, no una resolucion CFD."
    )

# ---------------- DATOS ----------------

with tab5:

    st.subheader("Tabla completa de simulacion")

    df = pd.DataFrame({
        "Posicion": result["distance"],
        "Diametro_m": result["D"],
        "Area_m2": result["A"],
        "Velocidad_m_s": result["V"],
        "Reynolds": result["Re"],
        "Factor_Darcy": result["f"],
        "Presion_Pa": result["P"],
        "Energia_Pa": result["E"],
        "Perdida_m": result["h_loss"]
    })

    st.dataframe(
        df.round(6),
        use_container_width=True
    )

    csv = df.to_csv(index=False).encode("utf-8")

    st.download_button(
        "📥 Descargar resultados CSV",
        data=csv,
        file_name="resultados_venturi.csv",
        mime="text/csv"
    )

# ---------------- CONCLUSIONES ----------------

st.divider()

st.subheader("Interpretacion de la simulacion")

st.markdown(f"""
- El area de entrada es **{A1:.6f} m²**.
- El area de garganta es **{A2:.6f} m²**.
- La velocidad aumenta desde **{V1:.4f} m/s**
  hasta **{V2:.4f} m/s**.
- El numero de Reynolds en la garganta es **{Re2:.0f}**.
- El modelo seleccionado es **{model}**.
- La perdida de carga calculada es **{h_total:.6f} m**.
""")

if np.any(result["P"] < 0):
    st.warning(
        "Se obtuvo presion manometrica negativa en alguna seccion. "
        "Revisa las condiciones de entrada y el riesgo de cavitacion."
    )

st.caption(
    "VENTURI SIMULATOR | Modelo matematico unidimensional | "
    "Investigacion universitaria"
)
