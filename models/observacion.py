"""Modelo básico de una observación peatonal y su forma tabular"""

from dataclasses import dataclass
from typing import Iterable

import pandas as pd

# columnas de la tabla de observaciones de un experimento (una fila por peaton y frame)
COLUMNAS_OBSERVACION = ["id_peaton", "frame", "x", "y", "z", "flag"]
TIPOS_OBSERVACION = {"id_peaton": "int64", "frame": "int64", "x": "float64",
                     "y": "float64", "z": "float64", "flag": "int64"}


# frozen + slots: son ma o meno 500 mil observaciones por archivo, así que mejor que pesen poco
# y que nadie las ande modificando por ahi
@dataclass(frozen=True, slots=True)
class Observacion:
    """Posicion registrada de un peaton en un frame (coordenadas en metros)"""

    # ojo esto sale de la columna 1 del archivo "number" la columna "id" trae -1
    # para un monton de gente distinta, asi que esa no sirve para identificar a nadie
    id_peaton: int
    frame: int
    x: float
    y: float
    z: float
    # 1 = detección directa; los otros valores son puntos interpolados o editados a mano.
    flag: int = 1


def tabla_vacia() -> pd.DataFrame:
    """DataFrame sin filas pero con las columnas y tipos de las observaciones"""
    return pd.DataFrame({c: pd.Series(dtype=t) for c, t in TIPOS_OBSERVACION.items()})


def a_tabla(observaciones: Iterable[Observacion]) -> pd.DataFrame:
    """lista de Observacion -> DataFrame con las columnas estandar (sirve pa los tests)"""
    filas = [(o.id_peaton, o.frame, o.x, o.y, o.z, o.flag) for o in observaciones]
    if not filas:
        return tabla_vacia()
    return pd.DataFrame(filas, columns=COLUMNAS_OBSERVACION).astype(TIPOS_OBSERVACION)


def a_observaciones(datos: pd.DataFrame) -> list[Observacion]:
    """DataFrame -> lista de Observacion en el mismo orden de las filas"""
    columnas = [datos[c].tolist() for c in COLUMNAS_OBSERVACION]
    return list(map(Observacion, *columnas))