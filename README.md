# Análisis de Trayectorias Peatonales

Pipeline científico reproducible y orientado a objetos para el análisis numérico, estadístico, espacial y modelado matemático de trayectorias peatonales en corredor cerrado (Programación Científica — Laboratorios 1 y 2).

Una sola ejecución desde terminal procesa los datos crudos, valida y limpia observaciones, ejecuta los análisis vectorizados con NumPy y Pandas, ajusta y valida los modelos lineal y de Weidmann con SciPy, exporta todas las tablas CSV y genera automáticamente las 8 figuras científicas con Matplotlib.

## Requisitos

- Python 3.10 o superior
- Dependencias declaradas en `requirements.txt`: `numpy`, `pandas`, `matplotlib` y `scipy`

## Instalación y ejecución en Linux

```bash
python3 --version
git clone https://github.com/pablocarvajal01-maker/An-lisis-de-Trayectorias-Peatonales.git
cd An-lisis-de-Trayectorias-Peatonales
```

Con entorno virtual (recomendado en distribuciones Linux con PEP 668):

```bash
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install -r requirements.txt
```

O instalación a nivel de usuario:

```bash
python3 -m pip install --user -r requirements.txt
```

Ejecución de pruebas y pipeline completo:

```bash
python3 -m unittest -v
python3 main.py --input ./data --output ./results
```

## Datos de entrada

Los registros experimentales se ubican en `data/` con el nombre `uni_corr_500_XX.txt` (`XX = 01` a `09`):

- `01`, `03`–`06`: coordenadas en metros, 16 fps por defecto.
- `02`: formato simplificado (`PersID Frame X Y Z`), 25 fps declarados en cabecera y ejes normalizados automáticamente al marco del corredor.
- `07`–`09`: coordenadas en centímetros (convertidas automáticamente a metros), 16 fps por defecto.

## Configuración por línea de comandos (CLI)

```bash
python3 main.py --help
```

| Parámetro | Por defecto | Descripción |
| :--- | :--- | :--- |
| `--input` | `./data` | Archivo `.txt` o directorio con experimentos |
| `--output` | `./results` | Directorio donde se guardan CSVs, configuración y `figuras/` |
| `--fps` | `16` | Frecuencia de muestreo por defecto [fps] cuando el archivo no la declara |
| `--ventana-suavizado` | `16` | Ventana `k` (frames) de la media móvil de rapidez (además de `k = 4` y `32`) |
| `--k-vecinos` | `10` | Cantidad `K` de vecinos más cercanos (`cKDTree`) para espaciamiento medio $\bar{s}_K$ |
| `--formato-figuras` | `png` | Formato de exportación de gráficos (`png` o `svg`) |
| `--resolucion-grilla` | `0.5` | Tamaño de celda en metros para el mapa de calor espacial |
| `--estrategia-validacion` | `experimentos` | Estrategia principal de validación train/test (`experimentos` o `bloques_temporales`); ambas se registran en los CSV |
| `--proporcion-entrenamiento` | `0.8` | Fracción de entrenamiento para validación por bloques temporales |

Ejemplos:

```bash
# Ejecución estándar (todas las etapas, CSVs y 8 figuras PNG)
python3 main.py --input ./data --output ./results

# Exportar figuras en SVG con grilla espacial de 0.25 m y validación por bloques temporales
python3 main.py --input ./data --output ./results --formato-figuras svg --resolucion-grilla 0.25 --estrategia-validacion bloques_temporales
```

## Arquitectura del pipeline (POO)

- `models/`: entidades de dominio (`Observacion`, `Trayectoria`, `Corredor`, `Zona`, `Experimento`, `ResultadoAnalisis`).
- `pipeline/`: infraestructura (`ContextoPipeline`, `EtapaPipeline`, `Pipeline`, utilidades de paralelización en `paralelo.py`).
- `stages/`: etapas modulares ejecutadas secuencialmente por `main.py`:
  1. `CargaExperimentos` — carga tabular con Pandas, detección de unidades y framerate.
  2. `ValidacionExperimentos` — orden temporal, finitos, rango físico, duplicados, saltos imposibles, trayectorias cortas, conteo de huecos y consistencia geométrica.
  3. `AnalisisCinematico` — $d_i$, $\Delta t_i$, $v_i$, instante $t_v$, aceleración tangencial $a_i^{(t)}$ y suavizado por media móvil con NumPy/Pandas.
  4. `BenchmarkVectorizacion` — consistencia numérica y tiempos Lab 1 (bucles) vs. NumPy vectorizado.
  5. `AnalisisEstadistico` — estadística descriptiva completa en ambas unidades de análisis (`instantanea` y `por_peaton`) e identificación de atípicos `1.5·IQR` sin eliminación.
  6. `AnalisisEspaciamiento` — $K$ vecinos más cercanos (`scipy.spatial.cKDTree`) sin periodicidad artificial, mitigación de bordes y emparejamiento compatible $(\bar{s}_K, v)$.
  7. `ModeladoVelocidadEspaciamiento` — ajuste lineal y Weidmann con `scipy.optimize.curve_fit`, métricas (MSE, RMSE, $R^2$), residuos, $SE$/$IC_{95\%}$ y validación fuera de muestra (`experimentos` y `bloques_temporales`).
  8. `AnalisisIndividual` — indicadores individuales y detección vectorizada de detenciones.
  9. `AnalisisEspacial` — métricas por zonas del corredor y grilla espacial 2D en NumPy.
  10. `ComparacionExperimentos` — densidad, flujo por cruces ($J$, $J/W$), relación fundamental ($q = \rho \cdot v$) y resumen comparativo integral.
  11. `Visualizacion` — generación automática de las 8 figuras científicas en `<output>/figuras/`.
  12. `ExportacionResultados` — exportación de tablas CSV, limpieza, series temporales, mapa de calor y datos validados.

## Resultados generados automáticamente

En la carpeta de `--output` (por defecto `results/`):

- **Configuración y validación**:
  - `configuracion.json`: parámetros y marca de tiempo UTC de la ejecución.
  - `limpieza.csv`: registro de observaciones iniciales, descartadas por regla, huecos temporales y puntos fuera de paredes nominales.
  - `datos_validados/<experimento>.csv`: observaciones procesadas y validadas por experimento.
- **Análisis numérico, estadístico, temporal y espacial**:
  - `benchmark_vectorizacion.csv`: comparación numérica y de tiempos Lab 1 vs. NumPy.
  - `estadistica_velocidades.csv`: media, mediana, mín, máx, varianza, desv. estándar, Q1, Q3, IQR, P10 y P90 por experimento (`instantanea` y `por_peaton`).
  - `atipicos_iqr.csv`: diagnóstico de observaciones marcadas por `1.5·IQR` (sin eliminarlas).
  - `serie_velocidad_temporal.csv`: evolución temporal por segundo de rapidez original, suavizada y aceleración tangencial $a_t$.
  - `mapa_calor_espacial.csv`: agregación espacial en cuadrícula (frecuencia acumulada, densidad media temporal y densidad instantánea en el frame pico).
  - `individual.csv`, `zonas.csv`, `densidad.csv` (incluye $q = \rho\cdot v$), `flujo.csv` (ventanas completas, $J$ y $J/W$).
  - `resumen_experimentos.csv`: tabla comparativa consolidada entre experimentos.
- **Espaciamiento y modelado**:
  - `espaciamiento_resumen.csv` y `espaciamiento/<experimento>.csv`: espaciamiento medio $\bar{s}_{10}$ y pares $(\bar{s}_{10}, v)$.
  - `modelado_parametros.csv`: parámetros estimados ($a, b, v_0, T, \ell$), $SE$ e $IC_{95\%}$.
  - `modelado_metricas.csv` y `modelado_resumen_residuos.csv`: MSE, RMSE, $R^2$ y estadísticos de residuos en `train`, `test` y `aparte`.
  - `modelado/predicciones_<experimento>.csv`: valores observados, predicciones y residuos de ambos modelos.
- **Visualizaciones científicas automáticas** (`<output>/figuras/*.png` o `*.svg`):
  1. `fig1_trayectorias` — trayectorias espaciales en el corredor.
  2. `fig2_histograma_velocidades` — histogramas de velocidad por experimento (instantánea vs. media por peatón).
  3. `fig3_caja_velocidades` — diagramas de caja por experimento (`1.5·IQR`).
  4. `fig4_serie_velocidad` — serie temporal de rapidez original vs. suavizada (`k = 4, 16, 32`).
  5. `fig5_mapa_ocupacion` — mapa de calor espacial distinguiendo frecuencia acumulada de observaciones vs. densidad instantánea pico.
  6. `fig6_espaciamiento_velocidad` — $\bar{s}_{10}$ frente a velocidad con curvas lineal y de Weidmann.
  7. `fig7_residuos` — residuos frente a $\bar{s}_{10}$ y su distribución.
  8. `fig8_flujo_densidad` — comparación de flujo específico ($q = \rho\cdot v$) y flujo por cruces ($J/W$) frente a densidad.

*(Nota: el script legado `graficos.py` y la carpeta `figuras/` de la raíz corresponden al Laboratorio 1; para el Laboratorio 2 todas las figuras se generan automáticamente dentro de `<output>/figuras/` al ejecutar `main.py`.)*

## Tests

```bash
python3 -m unittest -v
```

En Linux se utiliza `python3` y en Windows normalmente `python` (o `py`). La versión mínima requerida es Python 3.10.
