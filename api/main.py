"""API para predecir si un tumor de mama es maligno o benigno.

Usa el mismo modelo y la misma lógica que la inferencia por lotes de la
carpeta docker/: carga docker/modelo.joblib y reutiliza docker/inferencia.py,
así las dos formas de usar el modelo predicen exactamente igual.

Uso (desde la raíz del proyecto):
    uvicorn api.main:app --reload
"""

import sys
from pathlib import Path

import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, ConfigDict, Field

# docker/ tiene el script de inferencia y el modelo: se agrega al path para importarlo
CARPETA_DOCKER = Path(__file__).resolve().parent.parent / "docker"
sys.path.insert(0, str(CARPETA_DOCKER))

import inferencia  # noqa: E402

ARTEFACTOS = inferencia.cargar_artefactos()
COLUMNAS = ARTEFACTOS["columnas"]
UMBRAL = float(ARTEFACTOS["umbral"])

# Un tumor de ejemplo (del conjunto de test) para la documentación de /docs
EJEMPLO = (
    inferencia.normalizar_columnas(
        pd.read_csv(CARPETA_DOCKER / "tumores_ejemplo.csv", sep=None, engine="python")
    )
    .loc[0, COLUMNAS]
    .astype(float)
    .to_dict()
)


class Tumor(BaseModel):
    """Las 20 medidas de los núcleos celulares que usa el modelo.

    Son las variables que quedaron después de eliminar las que tenían una
    correlación mayor a 0.9 con otra. Ninguna medida puede ser negativa.
    """

    model_config = ConfigDict(json_schema_extra={"examples": [EJEMPLO]})

    radius_mean: float = Field(ge=0, description="Radio promedio de los núcleos")
    texture_mean: float = Field(ge=0, description="Textura promedio (desvío de la escala de grises)")
    smoothness_mean: float = Field(ge=0, description="Suavidad promedio del contorno")
    compactness_mean: float = Field(ge=0, description="Compacidad promedio (perímetro² / área − 1)")
    concavity_mean: float = Field(ge=0, description="Concavidad promedio del contorno")
    symmetry_mean: float = Field(ge=0, description="Simetría promedio")
    fractal_dimension_mean: float = Field(ge=0, description="Dimensión fractal promedio del contorno")
    radius_se: float = Field(ge=0, description="Error estándar del radio")
    texture_se: float = Field(ge=0, description="Error estándar de la textura")
    smoothness_se: float = Field(ge=0, description="Error estándar de la suavidad")
    compactness_se: float = Field(ge=0, description="Error estándar de la compacidad")
    concavity_se: float = Field(ge=0, description="Error estándar de la concavidad")
    concave_points_se: float = Field(ge=0, description="Error estándar de los puntos cóncavos")
    symmetry_se: float = Field(ge=0, description="Error estándar de la simetría")
    fractal_dimension_se: float = Field(ge=0, description="Error estándar de la dimensión fractal")
    smoothness_worst: float = Field(ge=0, description="Peor valor de suavidad (promedio de los 3 más altos)")
    compactness_worst: float = Field(ge=0, description="Peor valor de compacidad")
    concavity_worst: float = Field(ge=0, description="Peor valor de concavidad")
    symmetry_worst: float = Field(ge=0, description="Peor valor de simetría")
    fractal_dimension_worst: float = Field(ge=0, description="Peor valor de dimensión fractal")


# Si se vuelve a exportar el modelo con otras variables, la API no arranca
# en lugar de predecir con columnas equivocadas.
if list(Tumor.model_fields) != COLUMNAS:
    raise RuntimeError(
        "Las variables de la clase Tumor no coinciden con las del modelo. "
        f"El modelo usa: {', '.join(COLUMNAS)}"
    )


class Prediccion(BaseModel):
    probabilidad_maligno: float
    diagnostico: str
    umbral: float


app = FastAPI(
    title="Clasificación de tumores de mama",
    description=(
        "Predice si un tumor de mama es **maligno o benigno** a partir de las "
        "características de los núcleos celulares (dataset Breast Cancer Wisconsin). "
        "Modelo: RobustScaler + regresión logística balanceada, con un umbral de "
        "decisión elegido para priorizar el recall de la clase maligna.\n\n"
        "**Proyecto educativo. No es una herramienta de diagnóstico médico.**"
    ),
    version="1.0.0",
)


def predecir_tumores(tumores: list) -> list[Prediccion]:
    """Pasa los tumores por el mismo pipeline y el mismo umbral que inferencia.py."""
    datos = pd.DataFrame([tumor.model_dump() for tumor in tumores])
    try:
        probabilidades = inferencia.predecir(datos, ARTEFACTOS)
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error))

    return [
        Prediccion(
            probabilidad_maligno=round(float(probabilidad), 4),
            diagnostico="Maligno" if probabilidad >= UMBRAL else "Benigno",
            umbral=round(UMBRAL, 4),
        )
        for probabilidad in probabilidades
    ]


@app.get("/salud")
def salud() -> dict:
    """Confirma que la API está funcionando y que el modelo está cargado."""
    return {"estado": "ok", "variables": len(COLUMNAS), "umbral": round(UMBRAL, 4)}


@app.post("/predecir", response_model=Prediccion)
def predecir(tumor: Tumor) -> Prediccion:
    """Predice el diagnóstico de un tumor."""
    return predecir_tumores([tumor])[0]


@app.post("/predecir/lote", response_model=list[Prediccion])
def predecir_lote(tumores: list[Tumor]) -> list[Prediccion]:
    """Predice el diagnóstico de varios tumores en un solo pedido."""
    if not tumores:
        raise HTTPException(status_code=422, detail="la lista de tumores está vacía")
    return predecir_tumores(tumores)
