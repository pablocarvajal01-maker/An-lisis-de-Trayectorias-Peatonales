"""Etapa de validación y filtrado de las observaciones de cada experimento.

Todas las reglas trabajan sobre el DataFrame del experimento y quedan contadas en
experimento.limpieza, pa poder documentar que se saco y por que:

  fuera_de_rango       flag pedido o posicion fuera del rango fisico, como basura como y = -1260
  frames_invalidos     frame negativo
  frames_duplicados    mismo peaton o frame repetido, se queda la primera fila
  saltos_imposibles    puntos que implican una velocidad sobre velocidad_max
  trayectorias_cortas  filas de peatones con menos de min_observaciones
"""

from dataclasses import replace

import numpy as np
import pandas as pd

from models.experimento import Experimento
from models.observacion import a_observaciones
from pipeline.contexto import ContextoPipeline
from pipeline.etapa import EtapaPipeline


class ValidacionExperimentos(EtapaPipeline[list[Experimento], list[Experimento]]):
    """Valida y filtra observaciones inconsistentes en cada experimento."""

    def __init__(
        self,
        solo_flag_1: bool = False,
        min_observaciones: int = 2,
        x_max_abs: float = 3.5,
        y_max_abs: float = 12.0,
        velocidad_max: float = 5.0,
    ) -> None:
        self.solo_flag_1 = solo_flag_1
        self.min_observaciones = min_observaciones
        # rango fisico aceptado en m, el corredor mide 5 m de ancho asi que 3.5 deja margen
        self.x_max_abs = x_max_abs
        self.y_max_abs = y_max_abs
        # velocidad maxima creible entre dos observaciones en m/s; sobre eso es ruido del tracking
        self.velocidad_max = velocidad_max

    def ejecutar(
        self,
        experimentos: list[Experimento],
        contexto: ContextoPipeline,
    ) -> list[Experimento]:
        """Aplica las validaciones sobre cada experimento cargado."""
        validados = []
        for exp in experimentos:
            datos, conteo = self._validar(exp.datos, exp.fps_efectivo(contexto.fps))
            validados.append(replace(
                exp, datos=datos, observaciones=a_observaciones(datos),
                limpieza={**exp.limpieza, **conteo},
            ))
            print(
                f"  Validación {exp.nombre}: {len(exp.datos)} obs iniciales -> {len(datos)} obs finales "
                f"({conteo['fuera_de_rango']} fuera de rango, {conteo['saltos_imposibles']} saltos imposibles)."
            )
        return validados

    def _validar(self, datos: pd.DataFrame, fps: float) -> tuple[pd.DataFrame, dict[str, int]]:
        """Devuelve la tabla limpia, ordenada por peaton y frame, y cuantas filas saco cada regla"""
        conteo: dict[str, int] = {}

        # 1. rango fisico y flag, todo con mascaras booleanas
        validas = (datos["x"].abs() <= self.x_max_abs) & (datos["y"].abs() <= self.y_max_abs)
        if self.solo_flag_1:
            validas &= datos["flag"] == 1
        conteo["fuera_de_rango"] = int((~validas).sum())
        datos = datos[validas]

        # 2. frames negativos
        conteo["frames_invalidos"] = int((datos["frame"] < 0).sum())
        datos = datos[datos["frame"] >= 0]

        # 3. orden temporal y duplicados: sort estable, asi entre frames repetidos queda el primero leido
        datos = datos.sort_values(["id_peaton", "frame"], kind="stable")
        duplicados = datos.duplicated(["id_peaton", "frame"], keep="first")
        conteo["frames_duplicados"] = int(duplicados.sum())
        datos = datos[~duplicados]

        # 4. saltos imposibles
        sin_saltos = self._mascara_sin_saltos(datos, fps)
        conteo["saltos_imposibles"] = int((~sin_saltos).sum())
        datos = datos[sin_saltos]

        # 5. trayectorias demasiado cortas
        largo = datos.groupby("id_peaton")["frame"].transform("size")
        cortas = largo < self.min_observaciones
        conteo["trayectorias_cortas"] = int(cortas.sum())
        datos = datos[~cortas]

        return datos.reset_index(drop=True), conteo

    def _mascara_sin_saltos(self, datos: pd.DataFrame, fps: float) -> np.ndarray:
        """True pa las filas que se quedan

        La regla compara cada punto con el ultimo punto ACEPTADO (no con el anterior bruto),
        asi un punto malo aislado se descarta y el siguiente bueno se conserva. Eso hace que la
        decision de cada punto dependa de las anteriores, y por eso no se puede vectorizar entera.

        Lo que si se vectoriza: se calcula la velocidad contra el punto anterior de todos los
        puntos a la vez, y solo los peatones que tienen algun salto pasan por el recorrido
        secuencial. Si un peaton no tiene ningun salto, la regla secuencial lo deja entero igual.
        La tabla tiene que venir ordenada por peaton y frame y sin frames repetidos.
        """
        mascara = np.ones(len(datos), dtype=bool)
        if len(datos) < 2:
            return mascara
        ids = datos["id_peaton"].to_numpy()
        frames = datos["frame"].to_numpy()
        x, y = datos["x"].to_numpy(), datos["y"].to_numpy()

        mismo_peaton = ids[1:] == ids[:-1]
        dt = np.diff(frames) / fps
        velocidad = np.hypot(np.diff(x), np.diff(y)) / np.where(dt > 0, dt, np.inf)
        salto = mismo_peaton & (velocidad > self.velocidad_max)
        if not salto.any():
            return mascara

        # limites [inicio, fin) de cada peaton en la tabla ordenada
        cortes = np.flatnonzero(~mismo_peaton) + 1
        inicios = np.concatenate(([0], cortes))
        fines = np.concatenate((cortes, [len(datos)]))
        # peatones con al menos un salto (salto[i] es el paso de la fila i a la i+1)
        filas_con_salto = np.flatnonzero(salto) + 1
        peatones = np.unique(np.searchsorted(inicios, filas_con_salto, side="right") - 1)
        for p in peatones:
            ini, fin = inicios[p], fines[p]
            ultimo = ini
            for i in range(ini + 1, fin):
                dt_i = (frames[i] - frames[ultimo]) / fps
                if np.hypot(x[i] - x[ultimo], y[i] - y[ultimo]) / dt_i > self.velocidad_max:
                    mascara[i] = False
                else:
                    ultimo = i
        return mascara