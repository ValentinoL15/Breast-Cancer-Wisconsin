# Clasificación de tumores de mama con Docker

Imagen de Docker que predice si cada tumor de un CSV es **maligno o benigno**.
Recibe un CSV con las características de los núcleos celulares y devuelve el
mismo CSV con la probabilidad de malignidad y el diagnóstico predicho.

El modelo es el del notebook `notebook/breast_cancer.ipynb`: un Pipeline con
`RobustScaler` y regresión logística balanceada, con el umbral de decisión
elegido por validación cruzada para priorizar el recall de la clase maligna.

> **Proyecto educativo.** No es una herramienta de diagnóstico médico.

## Contenido de la carpeta

- `inferencia.py`: el script de inferencia. Valida la entrada, aplica el
  pipeline y el umbral. No entrena nada.
- `modelo.joblib`: todo lo aprendido en el entrenamiento, exportado desde el
  notebook: el pipeline ajustado con el train (escalador + regresión
  logística), el umbral de decisión y la lista de columnas que usa el modelo.
- `requirements.txt`: solo las librerías necesarias para la inferencia, con las
  mismas versiones que en el entrenamiento.
- `Dockerfile`: cómo se arma la imagen.
- `tumores_ejemplo.csv`: tumores del conjunto de test, sin el diagnóstico, para
  probar la imagen.

## Requisitos

Tener Docker instalado (en Windows, Docker Desktop abierto).

## Construir la imagen

Desde esta carpeta (`docker/`):

```bash
docker build -t cancer-mama .
```

## Correr la inferencia

El contenedor no ve los archivos de la computadora: hay que montarle la carpeta
donde están los CSV con `-v`. En estos ejemplos se monta la carpeta actual como
`/datos` y se le pasan el archivo de entrada y el de salida con esa ruta.

En Windows (PowerShell):

```powershell
docker run --rm -v "${PWD}:/datos" cancer-mama /datos/tumores_ejemplo.csv /datos/predicciones.csv
```

En Linux o macOS:

```bash
docker run --rm -v "$(pwd):/datos" cancer-mama /datos/tumores_ejemplo.csv /datos/predicciones.csv
```

Al terminar, el contenedor informa cuántos tumores procesó y cuántos clasificó
como malignos, y deja `predicciones.csv` en la carpeta actual. `--rm` borra el
contenedor cuando termina.

## Formato de entrada

Un CSV con una fila por tumor, con el formato del dataset original
(Breast Cancer Wisconsin), separado por `;` o por `,`. Tiene que tener, al
menos, las columnas que usa el modelo: las variables que quedaron después de
eliminar las que tenían una correlación mayor a 0.9 con otra.

Los nombres de columnas con espacios (por ejemplo `concave points_mean`) se
aceptan: el script los convierte a `concave_points_mean`. Las demás columnas
(por ejemplo `id`) se ignoran y se copian tal cual a la salida.

El script termina con un error si falta alguna columna del modelo, o si hay
valores vacíos, no numéricos o negativos en esas columnas.

## Formato de salida

El mismo CSV de entrada con dos columnas más:

- `probabilidad_maligno`: probabilidad estimada de que el tumor sea maligno.
- `diagnostico_predicho`: `Maligno` si la probabilidad alcanza el umbral
  elegido en el notebook y `Benigno` en caso contrario.
