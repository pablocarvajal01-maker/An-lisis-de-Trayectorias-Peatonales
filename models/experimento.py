"""Entidad que agrupa los datos y resultados de un experimento."""

from dataclasses import dataclass, field

import pandas as pd

from .observacion import Observacion, tabla_vacia
from .trayectoria import Trayectoria


@dataclass
class Experimento:"""Entidad que agrupa los datos y resultados de un experimento."""

from dataclasses import dataclass, field

import pandas as pd

from .observacion import Observacion, tabla_vacia
from .trayectoria import Trayectoria


@dataclass
class Experimento:
    """Representa un conjunto de observaciones y sus análisis."""

    nombre: str
    observaciones: list[Observacion] = field(default_factory=list)
    trayectorias: list[Trayectoria] = field(default_factory=list)
    resultados_individuales: dict[int, dict[str, float]] = field(default_factory=dict)
    resultados_colectivos: dict[str, any] = field(default_factory=dict)
    # fps que declara el archivo, None si no dice nada; ahi se usa el de --fps
    fps: float | None = None
    # tabla con una fila por (peaton, frame): id_peaton, frame, x, y, z, flag
    datos: pd.DataFrame = field(default_factory=tabla_vacia)
    # cuantas filas saco cada regla de limpieza, pa dejar documentadas las decisiones
    limpieza: dict[str, int] = field(default_factory=dict)
    # una fila por tramo (dx, dy, d, dt, v, t_v, a_t, suavizados); la llena AnalisisCinematico
    cinematica: pd.DataFrame | None = None
    # una fila por peaton con distancia, tiempo y velocidades; la llena AnalisisCinematico
    cinematica_peaton: pd.DataFrame | None = None

    def fps_efectivo(self, fps_por_defecto: float) -> float:
        """fps propio del experimento si lo trae, si no el que viene por defecto"""
        return self.fps if self.fps is not None else fps_por_defecto
    """Representa un conjunto de observaciones y sus análisis."""

    nombre: str
    observaciones: list[Observacion] = field(default_factory=list)
    trayectorias: list[Trayectoria] = field(default_factory=list)
    resultados_individuales: dict[int, dict[str, float]] = field(default_factory=dict)
    resultados_colectivos: dict[str, any] = field(default_factory=dict)
    # fps que declara el archivo, None si no dice nada; ahi se usa el de --fps
    fps: float | None = None
    # tabla con una fila por (peaton, frame): id_peaton, frame, x, y, z, flag
    datos: pd.DataFrame = field(default_factory=tabla_vacia)
    # cuantas filas saco cada regla de limpieza, pa dejar documentadas las decisiones
    limpieza: dict[str, int] = field(default_factory=dict)

    def fps_efectivo(self, fps_por_defecto: float) -> float:
        """fps propio del experimento si lo trae, si no el que viene por defecto"""
        return self.fps if self.fps is not None else fps_por_defecto