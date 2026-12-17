"""Predice si cada tumor de un CSV es maligno o benigno.

Lee un CSV con las características de los núcleos celulares, en el formato del
dataset original (separado por ';' o por ','), y escribe otro con dos columnas
más: probabilidad_maligno y diagnostico_predicho.

Uso:
    python inferencia.py <tumores.csv> <predicciones.csv>
"""

import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

MODELO = Path(__file__).parent / "modelo.joblib"


def cargar_artefactos(ruta: Path = MODELO) -> dict:
    """Carga el pipeline entrenado, el umbral de decisión y las columnas que usa el modelo."""
    return joblib.load(ruta)


def normalizar_columnas(datos: pd.DataFrame) -> pd.DataFrame:
    """Unifica los nombres de columnas: 'concave points_mean' pasa a 'concave_points_mean'."""
    datos = datos.copy()
    datos.columns = datos.columns.str.strip().str.replace(" ", "_")
    return datos


def validar_entrada(datos: pd.DataFrame, artefactos: dict) -> pd.DataFrame:
    """Controla que estén todas las columnas del modelo y que sus valores sean números válidos."""
    columnas = artefactos["columnas"]
    faltantes = [columna for columna in columnas if columna not in datos.columns]
    if faltantes:
        raise ValueError(f"le faltan las columnas {', '.join(faltantes)}")

    entrada = datos[columnas].apply(pd.to_numeric, errors="coerce")

    filas_invalidas = entrada.index[entrada.isna().any(axis=1)]
    if len(filas_invalidas) > 0:
        # +2: una fila por el encabezado y otra porque las filas del CSV empiezan en 1
        numeros = ", ".join(str(fila + 2) for fila in filas_invalidas[:10])
        raise ValueError(f"tiene valores vacíos o no numéricos en las filas {numeros}")

    negativos = entrada.index[(entrada < 0).any(axis=1)]
    if len(negativos) > 0:
        numeros = ", ".join(str(fila + 2) for fila in negativos[:10])
        raise ValueError(f"tiene valores negativos (imposibles en estas medidas) en las filas {numeros}")

    return entrada


def predecir(datos: pd.DataFrame, artefactos: dict) -> pd.Series:
    """Devuelve la probabilidad de que cada tumor sea maligno.

    El pipeline incluye el RobustScaler ajustado con el train, así que recibe
    los valores originales y los escala solo.
    """
    entrada = validar_entrada(datos, artefactos)
    probabilidades = artefactos["pipeline"].predict_proba(entrada)[:, 1]
    return pd.Series(probabilidades, index=datos.index)


def main(entrada: str, salida: str) -> None:
    """Predice el diagnóstico de cada tumor de entrada y guarda el resultado en salida."""
    artefactos = cargar_artefactos()
    try:
        tumores = normalizar_columnas(pd.read_csv(entrada, sep=None, engine="python"))
    except FileNotFoundError:
        sys.exit(f"Error: no se encontró el archivo {entrada}")

    try:
        probabilidades = predecir(tumores, artefactos)
    except ValueError as error:
        sys.exit(f"Error: {entrada} {error}")

    tumores["probabilidad_maligno"] = probabilidades.round(4)
    tumores["diagnostico_predicho"] = np.where(
        probabilidades >= artefactos["umbral"], "Maligno", "Benigno"
    )
    tumores.to_csv(salida, index=False)

    malignos = int((tumores["diagnostico_predicho"] == "Maligno").sum())
    print(f"{len(tumores)} tumores procesados; {malignos} clasificados como malignos "
          f"(umbral = {artefactos['umbral']:.2f}).")
    print(f"Predicciones guardadas en {salida}")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit("Uso: python inferencia.py <tumores.csv> <predicciones.csv>")
    main(sys.argv[1], sys.argv[2])
