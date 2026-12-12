"""Punto de entrada"""

import argparse
import sys
from pathlib import Path
from typing import Sequence

from pipeline.contexto import (
    ContextoPipeline,
    ESTRATEGIA_VALIDACION_DEFECTO,
    ESTRATEGIAS_VALIDACION_VALIDAS,
    FORMATO_FIGURAS_DEFECTO,
    FORMATOS_FIGURAS_VALIDOS,
    FPS_EXPERIMENTOS,
    K_VECINOS_DEFECTO,
    PROPORCION_ENTRENAMIENTO_DEFECTO,
    RESOLUCION_GRILLA_DEFECTO,
    VENTANA_SUAVIZADO_DEFECTO,
)
from pipeline.pipeline import Pipeline
from stages import (
    AnalisisCinematico,
    AnalisisEspacial,
    AnalisisEspaciamiento,
    AnalisisEstadistico,
    AnalisisIndividual,
    BenchmarkVectorizacion,
    CargaExperimentos,
    ComparacionExperimentos,
    Visualizacion,      
    ExportacionResultados,
    ModeladoVelocidadEspaciamiento,
    ValidacionExperimentos,
)


def crear_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Pipeline de Análisis de Trayectorias Peatonales"
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("./data"),
        help="Archivo o directorio de entrada (por defecto: ./data)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("./results"),
        help="Directorio de salida (por defecto: ./results)",
    )
    parser.add_argument(
        "--fps",
        type=float,
        default=FPS_EXPERIMENTOS,
        help=f"Frecuencia de muestreo de los experimentos, en cuadros por segundo (por defecto: {FPS_EXPERIMENTOS:g})",
    )
    parser.add_argument(
        "--ventana-suavizado",
        type=int,
        default=VENTANA_SUAVIZADO_DEFECTO,
        help=f"Tamaño de ventana k (en frames) para la media móvil de velocidad (por defecto: {VENTANA_SUAVIZADO_DEFECTO})",
    )
    parser.add_argument(
        "--k-vecinos",
        type=int,
        default=K_VECINOS_DEFECTO,
        help=f"Cantidad K de vecinos más cercanos para espaciamiento medio (por defecto: {K_VECINOS_DEFECTO})",
    )
    parser.add_argument(
        "--formato-figuras",
        choices=FORMATOS_FIGURAS_VALIDOS,
        default=FORMATO_FIGURAS_DEFECTO,
        help=f"Formato de exportación para gráficos científicos (por defecto: {FORMATO_FIGURAS_DEFECTO})",
    )
    parser.add_argument(
        "--resolucion-grilla",
        type=float,
        default=RESOLUCION_GRILLA_DEFECTO,
        help=f"Tamaño de celda en metros para el mapa de calor espacial (por defecto: {RESOLUCION_GRILLA_DEFECTO:g})",
    )
    parser.add_argument(
        "--estrategia-validacion",
        choices=ESTRATEGIAS_VALIDACION_VALIDAS,
        default=ESTRATEGIA_VALIDACION_DEFECTO,
        help=f"Estrategia de separación train/test para modelado (por defecto: {ESTRATEGIA_VALIDACION_DEFECTO})",
    )
    parser.add_argument(
        "--proporcion-entrenamiento",
        type=float,
        default=PROPORCION_ENTRENAMIENTO_DEFECTO,
        help=f"Fracción de datos para ajuste en validación por bloques temporales (por defecto: {PROPORCION_ENTRENAMIENTO_DEFECTO:g})",
    )
    return parser


def main(argumentos: Sequence[str] | None = None) -> int:
    """Configura y ejecuta las etapas del pipeline"""
    # Windows redirige la salida en cp1252 y los mensajes llevan rho, s barra, etc.
    for flujo in (sys.stdout, sys.stderr):
        if hasattr(flujo, "reconfigure"):
            flujo.reconfigure(encoding="utf-8", errors="replace")

    configuracion = crear_parser().parse_args(argumentos)
    try:
        contexto = ContextoPipeline(
            ruta_entrada=configuracion.input,
            ruta_salida=configuracion.output,
            fps=configuracion.fps,
            ventana_suavizado=configuracion.ventana_suavizado,
            k_vecinos=configuracion.k_vecinos,
            formato_figuras=configuracion.formato_figuras,
            resolucion_grilla=configuracion.resolucion_grilla,
            estrategia_validacion=configuracion.estrategia_validacion,
            proporcion_entrenamiento=configuracion.proporcion_entrenamiento,
        )
    except ValueError as error:
        print(f"Error de configuración: {error}", file=sys.stderr)
        return 1

    modelado = ModeladoVelocidadEspaciamiento()

    etapas = [
        CargaExperimentos(),
        ValidacionExperimentos(),
        AnalisisCinematico(),
        BenchmarkVectorizacion(),
        AnalisisEstadistico(),
        AnalisisEspaciamiento(),
        modelado,
        AnalisisIndividual(),
        AnalisisEspacial(),
        ComparacionExperimentos(),
        Visualizacion(modelado),
        ExportacionResultados(),
    ]
    pipeline = Pipeline(etapas)

    print("Configuración seleccionada:")
    print(f"  Entrada: {contexto.ruta_entrada}")
    print(f"  Salida: {contexto.ruta_salida}")
    print(f"  Frecuencia (fps): {contexto.fps:g}")
    print(f"  Ventana suavizado (k): {contexto.ventana_suavizado}")
    print(f"  Vecinos cercanos (K): {contexto.k_vecinos}")
    print(f"  Formato figuras: {contexto.formato_figuras}")
    print(f"  Resolución grilla [m]: {contexto.resolucion_grilla:g}")
    print(
        f"  Validación modelos: {contexto.estrategia_validacion} "
        f"(train={contexto.proporcion_entrenamiento:g})"
    )

    if not pipeline.ejecutar(contexto):
        return 1

    try:
        ruta_config = contexto.guardar_json()
        print(f"  configuracion.json guardada en {ruta_config}")
    except OSError as error:
        print(f"Error al guardar configuracion.json: {error}", file=sys.stderr)
        return 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())