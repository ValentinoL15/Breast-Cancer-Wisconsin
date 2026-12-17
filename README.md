# Clasificación de tumores de mama: Breast Cancer Wisconsin

Modelo de machine learning que predice si un tumor de mama es **maligno o benigno** a partir de características de los núcleos celulares, obtenidas de imágenes digitalizadas de una punción aspirativa con aguja fina (PAAF).

> **Proyecto educativo.** Este modelo no es una herramienta de diagnóstico médico y no debe usarse para tomar decisiones clínicas.

## Resultados principales

Modelo final: **`RobustScaler` + regresión logística balanceada**, con un umbral de decisión de **0.29**, evaluado una sola vez sobre el conjunto de test (114 tumores: 71 benignos y 43 malignos).

| Métrica (clase maligna) | Valor |
|---|---|
| **Recall** | **0.98** (42 de 43 tumores malignos detectados) |
| Precision | 0.88 |
| F1-score | 0.92 |
| Accuracy | 0.94 |
| ROC-AUC | 0.997 |

|  | Predicho benigno | Predicho maligno |
|---|---|---|
| **Benigno real** | 65 | 6 |
| **Maligno real** | 1 | 42 |

Para comparar, un modelo base que predice siempre la clase mayoritaria tiene un accuracy de alrededor de 0.62, pero un **recall de 0**: no detecta ningún tumor maligno.

## El problema

En el diagnóstico de cáncer, los dos errores posibles no tienen el mismo costo:

- **Falso negativo:** un tumor maligno clasificado como benigno. El paciente no recibe tratamiento. **Es el error más grave.**
- **Falso positivo:** un tumor benigno clasificado como maligno. Lleva a estudios adicionales, como una biopsia.

Por eso la métrica principal del proyecto es el **recall de la clase maligna**, y no el accuracy.

## Dataset

[Breast Cancer Wisconsin (Diagnostic)](https://www.kaggle.com/datasets/uciml/breast-cancer-wisconsin-data), del UCI Machine Learning Repository.

- **569 tumores** y **30 variables numéricas**.
- **Variable objetivo:** `diagnosis` (`M` = maligno, `B` = benigno), con una proporción aproximada de 37% malignos y 63% benignos.
- Se midieron **10 características** de los núcleos (radio, textura, perímetro, área, suavidad, compacidad, concavidad, puntos cóncavos, simetría y dimensión fractal). Cada una aparece en 3 versiones: **media** (`_mean`), **error estándar** (`_se`) y **peor valor** (`_worst`, el promedio de los 3 valores más grandes).

## Metodología

1. **División train/test (80/20) estratificada**, antes de cualquier análisis, para que el test represente datos nunca vistos.
2. **Análisis exploratorio solo sobre train:** distribuciones, outliers, balance de clases y correlaciones.
3. **Outliers conservados:** corresponden mayormente a tumores malignos, así que son información y no errores.
4. **Eliminación de variables redundantes:** se descartaron las variables con correlación absoluta mayor a 0.9 con otra, pasando de **30 a 20 variables**. El rendimiento en validación cruzada se mantuvo (recall 0.941 ± 0.042 con todas, frente a 0.935 ± 0.034 con el conjunto reducido).
5. **Pipeline (`RobustScaler` + regresión logística):** el escalado va dentro del Pipeline para que, en cada fold de la validación cruzada, se ajuste solo con datos de entrenamiento y no haya *data leakage*.
6. **Validación cruzada estratificada (5 folds)** para evaluar el modelo y compararlo con un baseline (`DummyClassifier`).
7. **Ajuste del hiperparámetro de regularización (`alpha`):** el ROC-AUC se mantuvo estable (0.988 a 0.992) para alpha ≤ 10. Se conservó alpha = 1.
8. **Ajuste del umbral de decisión:** a partir de probabilidades fuera de muestra (`cross_val_predict`) sobre train, se buscó el máximo recall con una precision mínima de 0.90. El umbral elegido fue **0.29**, en lugar del 0.5 por defecto.
9. **Entrenamiento final con todo train** y **evaluación única en test**.

## Limitaciones

- **Dataset chico:** el test tiene solo 43 tumores malignos, así que un único caso cambia el recall en más de 2 puntos.
- **Origen único:** los datos provienen de una sola institución, y el rendimiento podría variar con datos de otros centros o equipos.
- **En test, el umbral ajustado (0.29) obtuvo el mismo recall que el umbral 0.5**, con algunas falsas alarmas más. Se mantuvo porque fue elegido con validación cruzada y no mirando el test.

## Estructura del proyecto

```
Breast_Cancer_Wisconsin/
├── data/
│   └── data_cancer.csv          # dataset original
├── notebook/
│   └── breast_cancer.ipynb      # análisis completo: EDA, modelado y evaluación
├── docker/
│   ├── Dockerfile               # imagen para hacer inferencia con el modelo
│   ├── inferencia.py            # lee un CSV de tumores y devuelve las predicciones
│   ├── modelo.joblib            # pipeline entrenado + umbral + columnas
│   ├── tumores_ejemplo.csv      # tumores del test, sin diagnóstico, para probar
│   ├── requirements.txt         # dependencias de la inferencia
│   └── README.md                # instrucciones detalladas de la imagen
├── requirements.txt
├── .gitignore
└── README.md
```

## Cómo reproducirlo

Requiere **Python 3.14**.

```bash
git clone https://github.com/ValentinoL15/Breast_Cancer_Wisconsin.git
cd Breast_Cancer_Wisconsin

python -m venv venv
```

Activar el entorno virtual:

```bash
# Windows (PowerShell)
venv\Scripts\Activate.ps1

# Windows (Git Bash) / Linux / macOS
source venv/Scripts/activate   # en Linux/macOS: source venv/bin/activate
```

Instalar las dependencias y abrir el notebook:

```bash
pip install -r requirements.txt
```

Abrir `notebook/breast_cancer.ipynb` y ejecutar todas las celdas en orden (**Restart → Run All**).

## Inferencia con Docker

El modelo entrenado se puede usar sin instalar Python, con una imagen de Docker que recibe un CSV de tumores y devuelve el mismo CSV con dos columnas más: `probabilidad_maligno` y `diagnostico_predicho`. El modelo no se vuelve a entrenar: se usa el exportado desde el notebook.

Con Docker Desktop abierto, desde la carpeta `docker/`:

```powershell
docker build -t cancer-mama .
docker run --rm -v "${PWD}:/datos" cancer-mama /datos/tumores_ejemplo.csv /datos/predicciones.csv
```

En Linux, macOS o Git Bash, reemplazar `${PWD}` por `$(pwd)`.

Con el archivo de ejemplo (los 114 tumores del test), el contenedor clasifica **48 como malignos**: los mismos 42 verdaderos positivos y 6 falsos positivos de la evaluación en el notebook. Esto confirma que el modelo dentro del contenedor predice igual que en el entrenamiento.

Más detalles sobre el formato de entrada y salida en [`docker/README.md`](docker/README.md).

## Tecnologías

- Python 3.14
- pandas, NumPy
- Matplotlib, seaborn
- scikit-learn 1.10
- Docker

## Próximos pasos

- Exponer el modelo mediante una API para hacer predicciones sobre casos nuevos.

## Referencia del dataset

Wolberg, W., Mangasarian, O., Street, N., & Street, W. (1993). *Breast Cancer Wisconsin (Diagnostic)* [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5DW2B
