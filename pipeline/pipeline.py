"""Coordinación secuencial de etapas de procesamiento."""

import sys
import time
from typing import Any

from .contexto import ContextoPipeline
from .etapa import EtapaPipeline


class Pipeline:
    """Ejecuta una colección de etapas sobre un contexto compartido."""

    def __init__(self, etapas: list[EtapaPipeline[Any, Any]]) -> None:
        self._etapas = list(etapas)

    def ejecutar(self, contexto: ContextoPipeline) -> bool:
        """Pasa cada resultado a la etapa siguiente y se detiene ante errores o etapas pendientes."""
        resultado: Any = None
        inicio_total = time.perf_counter()
        for etapa in self._etapas:
            nombre_etapa = type(etapa).__name__
            print(f"Ejecutando etapa: {nombre_etapa}")
            inicio = time.perf_counter()
            try:
                resultado = etapa.ejecutar(resultado, contexto)
                # el tiempo va en su propia linea pa no cambiar el mensaje de cada etapa
                print(f"  [{nombre_etapa}: {time.perf_counter() - inicio:.1f} s]")
            except NotImplementedError as error:
                detalle = str(error) or "Etapa pendiente de implementación"
                print(f"Pipeline detenido en {nombre_etapa}: {detalle}.", file=sys.stderr)
                return False
            except (FileNotFoundError, ValueError, RuntimeError, OSError) as error:
                print(
                    f"Error en etapa {nombre_etapa} ({type(error).__name__}): {error}",
                    file=sys.stderr,
                )
                return False
        print(f"Tiempo total del pipeline: {time.perf_counter() - inicio_total:.1f} s")
        return True