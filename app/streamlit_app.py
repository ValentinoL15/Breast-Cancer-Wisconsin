"""Interfaz web para clasificar tumores de mama como malignos o benignos.

Usa el mismo modelo y la misma lógica que la inferencia por lotes y que la API:
carga docker/modelo.joblib y reutiliza docker/inferencia.py.

Uso (desde la raíz del proyecto):
    streamlit run app/streamlit_app.py
"""

import json
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

RAIZ = Path(__file__).resolve().parent.parent
CARPETA_DOCKER = RAIZ / "docker"
CARPETA_EJEMPLOS = RAIZ / "api" / "ejemplos"
sys.path.insert(0, str(CARPETA_DOCKER))

import inferencia  # noqa: E402

# Nombre en español de cada característica y de cada versión (media, error estándar, peor valor)
CARACTERISTICAS = {
    "radius": "Radio",
    "texture": "Textura",
    "smoothness": "Suavidad",
    "compactness": "Compacidad",
    "concavity": "Concavidad",
    "concave_points": "Puntos cóncavos",
    "symmetry": "Simetría",
    "fractal_dimension": "Dimensión fractal",
}
GRUPOS = {
    "mean": "Media",
    "se": "Error estándar",
    "worst": "Peor valor",
}


@st.cache_resource
def cargar_modelo() -> dict:
    """Carga el modelo una sola vez, aunque la página se vuelva a ejecutar."""
    return inferencia.cargar_artefactos()


@st.cache_data
def cargar_tumores_ejemplo() -> pd.DataFrame:
    """Los tumores del conjunto de test, sin diagnóstico."""
    return pd.read_csv(CARPETA_DOCKER / "tumores_ejemplo.csv", sep=None, engine="python")


def leer_json(nombre: str) -> dict:
    with open(CARPETA_EJEMPLOS / nombre, encoding="utf-8") as archivo:
        return json.load(archivo)


def separar_nombre(columna: str) -> tuple[str, str]:
    """'concave_points_se' -> ('concave_points', 'se')."""
    caracteristica, grupo = columna.rsplit("_", 1)
    return caracteristica, grupo


def formato_de(valor: float) -> tuple[str, float]:
    """Las medidas chicas (0.004) necesitan más decimales que las grandes (20.6)."""
    if abs(valor) < 1:
        return "%.5f", 0.001
    return "%.2f", 0.1


def cargar_en_formulario(valores: dict) -> None:
    """Escribe los valores en el estado de los campos del formulario."""
    for columna, valor in valores.items():
        st.session_state[columna] = float(valor)
    st.session_state.pop("resultado", None)


def agregar_predicciones(tumores: pd.DataFrame, artefactos: dict) -> pd.DataFrame:
    """Misma salida que inferencia.py: probabilidad y diagnóstico por tumor."""
    probabilidades = inferencia.predecir(tumores, artefactos)
    resultado = tumores.copy()
    resultado["probabilidad_maligno"] = probabilidades.round(4)
    resultado["diagnostico_predicho"] = [
        "Maligno" if p >= artefactos["umbral"] else "Benigno" for p in probabilidades
    ]
    return resultado


# ---------------------------------------------------------------- página
st.set_page_config(page_title="Clasificación de tumores de mama", page_icon="🔬", layout="wide")

artefactos = cargar_modelo()
COLUMNAS = artefactos["columnas"]
UMBRAL = float(artefactos["umbral"])

tumores_test = inferencia.normalizar_columnas(cargar_tumores_ejemplo())
EJEMPLO_TEST = tumores_test.loc[0, COLUMNAS].astype(float).to_dict()

# Valores iniciales del formulario: el primer tumor del test
for columna in COLUMNAS:
    st.session_state.setdefault(columna, EJEMPLO_TEST[columna])

with st.sidebar:
    st.header("Sobre el modelo")
    st.markdown(
        "**RobustScaler + regresión logística balanceada**, entrenada con el dataset "
        "*Breast Cancer Wisconsin (Diagnostic)*.\n\n"
        f"El umbral de decisión es **{UMBRAL:.2f}** (en lugar de 0.5): se eligió por "
        "validación cruzada para priorizar la detección de tumores malignos."
    )
    st.subheader("Resultados en test")
    col1, col2 = st.columns(2)
    col1.metric("Recall", "0.98")
    col2.metric("Precision", "0.88")
    col1.metric("Accuracy", "0.94")
    col2.metric("ROC-AUC", "0.997")
    st.caption("Detecta 42 de 43 tumores malignos del conjunto de test.")

st.title("🔬 Clasificación de tumores de mama")
st.markdown(
    "Predice si un tumor es **maligno o benigno** a partir de las características de los "
    "núcleos celulares, medidas en la imagen de una punción aspirativa con aguja fina (PAAF)."
)
st.warning(
    "**Proyecto educativo.** Este modelo no es una herramienta de diagnóstico médico "
    "y no debe usarse para tomar decisiones clínicas.",
    icon="⚠️",
)

pestaña_uno, pestaña_lote = st.tabs(["Un tumor", "Varios tumores (CSV)"])

# ---------------------------------------------------------------- un tumor
with pestaña_uno:
    st.markdown("Cargá un ejemplo o escribí las medidas, y después hacé clic en **Predecir**.")

    boton1, boton2, boton3, _ = st.columns([1, 1, 1, 2])
    boton1.button("Ejemplo maligno", on_click=cargar_en_formulario,
                  args=(leer_json("tumor_maligno.json"),), width="stretch")
    boton2.button("Ejemplo benigno", on_click=cargar_en_formulario,
                  args=(leer_json("tumor_benigno.json"),), width="stretch")
    boton3.button("Caso dudoso (del test)", on_click=cargar_en_formulario,
                  args=(EJEMPLO_TEST,), width="stretch")

    with st.form("formulario_tumor"):
        columnas_grupo = st.columns(len(GRUPOS))
        for columna_ui, (grupo, nombre_grupo) in zip(columnas_grupo, GRUPOS.items()):
            with columna_ui:
                st.subheader(nombre_grupo)
                for columna in COLUMNAS:
                    caracteristica, grupo_columna = separar_nombre(columna)
                    if grupo_columna != grupo:
                        continue
                    formato, paso = formato_de(EJEMPLO_TEST[columna])
                    st.number_input(
                        CARACTERISTICAS.get(caracteristica, caracteristica),
                        min_value=0.0,
                        step=paso,
                        format=formato,
                        key=columna,
                        help=f"Variable `{columna}`",
                    )
        predecir = st.form_submit_button("Predecir", type="primary", width="stretch")

    if predecir:
        tumor = pd.DataFrame([{columna: st.session_state[columna] for columna in COLUMNAS}])
        try:
            st.session_state["resultado"] = float(inferencia.predecir(tumor, artefactos).iloc[0])
        except ValueError as error:
            st.error(f"No se pudo predecir: {error}")

    if "resultado" in st.session_state:
        probabilidad = st.session_state["resultado"]
        es_maligno = probabilidad >= UMBRAL

        st.divider()
        res1, res2 = st.columns([1, 2])
        with res1:
            if es_maligno:
                st.error("### Maligno")
            else:
                st.success("### Benigno")
        with res2:
            st.metric("Probabilidad de maligno", f"{probabilidad:.1%}")
            st.progress(probabilidad)
            st.caption(
                f"Se clasifica como maligno si la probabilidad alcanza el umbral de {UMBRAL:.0%}."
            )
            if abs(probabilidad - UMBRAL) < 0.1:
                st.info(
                    "La probabilidad está cerca del umbral: es un caso dudoso, en el que el "
                    "modelo no tiene una respuesta clara.",
                    icon="ℹ️",
                )

# ---------------------------------------------------------------- varios tumores
with pestaña_lote:
    st.markdown(
        "Subí un CSV con una fila por tumor, en el formato del dataset original "
        "(separado por `;` o por `,`). Tiene que tener, al menos, estas columnas:"
    )
    st.code(", ".join(COLUMNAS), language=None)

    archivo = st.file_uploader("CSV de tumores", type="csv")
    usar_ejemplo = st.toggle("Usar los 114 tumores del conjunto de test", value=archivo is None)

    tumores = None
    if archivo is not None and not usar_ejemplo:
        try:
            tumores = inferencia.normalizar_columnas(pd.read_csv(archivo, sep=None, engine="python"))
        except Exception as error:  # el archivo puede venir con cualquier formato
            st.error(f"No se pudo leer el archivo: {error}")
    elif usar_ejemplo:
        tumores = tumores_test

    if tumores is not None:
        try:
            resultado = agregar_predicciones(tumores, artefactos)
        except ValueError as error:
            st.error(f"El archivo {error}")
        else:
            malignos = int((resultado["diagnostico_predicho"] == "Maligno").sum())
            met1, met2, met3 = st.columns(3)
            met1.metric("Tumores", len(resultado))
            met2.metric("Malignos", malignos)
            met3.metric("Benignos", len(resultado) - malignos)

            primeras = ["diagnostico_predicho", "probabilidad_maligno"]
            if "id" in resultado.columns:
                primeras.insert(0, "id")
            orden = primeras + [c for c in resultado.columns if c not in primeras]
            st.dataframe(
                resultado[orden],
                hide_index=True,
                column_config={
                    "probabilidad_maligno": st.column_config.ProgressColumn(
                        "Probabilidad de maligno", min_value=0.0, max_value=1.0, format="%.3f"
                    ),
                    "diagnostico_predicho": "Diagnóstico",
                },
            )
            st.download_button(
                "Descargar predicciones (CSV)",
                resultado.to_csv(index=False).encode("utf-8"),
                file_name="predicciones.csv",
                mime="text/csv",
            )
