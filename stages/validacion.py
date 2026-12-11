"""Etapa de validación y filtrado de las observaciones de cada experimento.

Todas las reglas trabajan sobre el DataFrame del experimento y quedan contadas en
experimento.limpieza, para documentar qué se excluyó y qué anomalías se detectaron:

  observaciones_iniciales  filas que ingresan a la etapa de validación
  valores_no_finitos       filas con NaN, inf o -inf en columnas numéricas
  fuera_de_rango           flag pedido o posición fuera del rango físico aceptado
  frames_invalidos         frame negativo
  frames_duplicados        mismo peatón y frame repetido (se conserva la primera fila)
  saltos_imposibles        puntos que implican una rapidez sobre velocidad_max
  trayectorias_cortas      filas de peatones con menos de min_observaciones
  observaciones_finales    filas válidas tras la limpieza
  peatones_iniciales       peatones únicos antes de validar
  peatones_finales         peatones únicos después de validar
  huecos_temporales        transiciones consecutivas con delta_frame > 1 (sin eliminar)
  frames_faltantes_total   suma de frames faltantes en huecos temporales (sin eliminar)
  fuera_paredes_corredor   observaciones válidas fuera de [corredor.x_min, corredor.x_max]
"""

from dataclasses import replace
import math

import numpy as np
import pandas as pd

from models.corredor import Corredor
from models.experimento import Experimento
from models.observacion import COLUMNAS_OBSERVACION, a_tabla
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
        corredor: Corredor | None = None,
    ) -> None:
        if isinstance(min_observaciones, bool) or not isinstance(min_observaciones, int) or min_observaciones < 1:
            raise ValueError(f"min_observaciones debe ser un entero >= 1, llegó: {min_observaciones!r}")
        for nombre, valor in (
            ("x_max_abs", x_max_abs),
            ("y_max_abs", y_max_abs),
            ("velocidad_max", velocidad_max),
        ):
            if isinstance(valor, bool) or not isinstance(valor, (int, float)) or not math.isfinite(valor) or valor <= 0:
                raise ValueError(f"{nombre} debe ser un número finito positivo, llegó: {valor!r}")

        self.solo_flag_1 = solo_flag_1
        self.min_observaciones = min_observaciones
        # rango fisico aceptado en m; el corredor nominal mide 5 m de ancho ([-2.5, 2.5]),
        # así que 3.5 deja margen para incertidumbre de cámara junto a paredes
        self.x_max_abs = float(x_max_abs)
        self.y_max_abs = float(y_max_abs)
        # velocidad maxima creible entre dos observaciones en m/s; sobre eso es ruido del tracking
        self.velocidad_max = float(velocidad_max)
        self.corredor = corredor or Corredor()

    def ejecutar(
        self,
        experimentos: list[Experimento],
        contexto: ContextoPipeline,
    ) -> list[Experimento]:
        """Aplica las validaciones sobre cada experimento cargado."""
        validados = []
        for exp in experimentos:
            # respaldo defensivo si alguien construyó Experimento solo con observaciones
            tabla_entrada = a_tabla(exp.observaciones) if exp.datos.empty and exp.observaciones else exp.datos
            fps = exp.fps_efectivo(contexto.fps)
            datos, conteo = self._validar(tabla_entrada, fps)
            limpieza = {**exp.limpieza, **conteo}
            validados.append(replace(
                exp,
                datos=datos,
                observaciones=[],
                limpieza=limpieza,
            ))
            print(
                f"  Validación {exp.nombre} ({fps:g} fps): "
                f"{conteo['observaciones_iniciales']} -> {conteo['observaciones_finales']} obs "
                f"({conteo['peatones_iniciales']} -> {conteo['peatones_finales']} peatones) | "
                f"descartadas: no_finitos={conteo['valores_no_finitos']}, "
                f"rango={conteo['fuera_de_rango']}, frames_inv={conteo['frames_invalidos']}, "
                f"dup={conteo['frames_duplicados']}, saltos={conteo['saltos_imposibles']}, "
                f"cortas={conteo['trayectorias_cortas']} | "
                f"diagnóstico: huecos={conteo['huecos_temporales']} "
                f"({conteo['frames_faltantes_total']} frames faltantes), "
                f"fuera_paredes={conteo['fuera_paredes_corredor']}."
            )
        return validados

    def _validar(self, datos: pd.DataFrame, fps: float) -> tuple[pd.DataFrame, dict[str, int]]:
        """Devuelve la tabla limpia, ordenada por peatón y frame, y el registro de limpieza."""
        self._validar_fps(fps)
        faltantes_col = [c for c in COLUMNAS_OBSERVACION if c not in datos.columns]
        if faltantes_col:
            raise ValueError(f"Faltan columnas requeridas en los datos: {faltantes_col}")

        conteo: dict[str, int] = {
            "observaciones_iniciales": int(len(datos)),
            "peatones_iniciales": int(datos["id_peaton"].nunique()) if not datos.empty else 0,
        }

        # 0. valores finitos en todas las columnas numéricas (evita NaN/inf silenciosos en x, y, z)
        finitos = np.isfinite(datos[COLUMNAS_OBSERVACION].to_numpy(dtype=float)).all(axis=1)
        conteo["valores_no_finitos"] = int((~finitos).sum())
        datos = datos[finitos]

        # 1. rango físico y flag con máscaras booleanas
        validas = (datos["x"].abs() <= self.x_max_abs) & (datos["y"].abs() <= self.y_max_abs)
        if self.solo_flag_1:
            validas &= datos["flag"] == 1
        conteo["fuera_de_rango"] = int((~validas).sum())
        datos = datos[validas]

        # 2. frames negativos
        conteo["frames_invalidos"] = int((datos["frame"] < 0).sum())
        datos = datos[datos["frame"] >= 0]

        # 3. orden temporal y duplicados: sort estable para conservar la primera fila leída
        datos = datos.sort_values(["id_peaton", "frame"], kind="stable")
        duplicados = datos.duplicated(["id_peaton", "frame"], keep="first")
        conteo["frames_duplicados"] = int(duplicados.sum())
        datos = datos[~duplicados]

        # 4. saltos imposibles (ruido de tracking sobre velocidad_max)
        sin_saltos = self._mascara_sin_saltos(datos, fps)
        conteo["saltos_imposibles"] = int((~sin_saltos).sum())
        datos = datos[sin_saltos]

        # 5. trayectorias con observaciones insuficientes
        largo = datos.groupby("id_peaton")["frame"].transform("size")
        cortas = largo < self.min_observaciones
        conteo["trayectorias_cortas"] = int(cortas.sum())
        datos = datos[~cortas].reset_index(drop=True)

        # 6. diagnósticos post-limpieza (sin eliminar observaciones válidas)
        huecos, frames_faltantes = self._analizar_huecos_temporales(datos)
        fuera_paredes = int(
            ((datos["x"] < self.corredor.x_min) | (datos["x"] > self.corredor.x_max)).sum()
        )
        conteo["observaciones_finales"] = int(len(datos))
        conteo["peatones_finales"] = int(datos["id_peaton"].nunique()) if not datos.empty else 0
        conteo["huecos_temporales"] = huecos
        conteo["frames_faltantes_total"] = frames_faltantes
        conteo["fuera_paredes_corredor"] = fuera_paredes

        return datos, conteo

    @staticmethod
    def _validar_fps(fps: float) -> None:
        if isinstance(fps, bool) or not isinstance(fps, (int, float)) or not math.isfinite(fps) or fps <= 0:
            raise ValueError(f"fps debe ser un número finito positivo, llegó: {fps!r}")

    @staticmethod
    def _analizar_huecos_temporales(datos: pd.DataFrame) -> tuple[int, int]:
        """Verifica intervalos estrictamente crecientes y cuenta frames faltantes por peatón."""
        if len(datos) < 2:
            return 0, 0
        ids = datos["id_peaton"].to_numpy()
        frames = datos["frame"].to_numpy()
        mismo_peaton = ids[1:] == ids[:-1]
        delta_frames = np.diff(frames)
        if np.any(mismo_peaton & (delta_frames <= 0)):
            raise ValueError("Se detectaron intervalos temporales no positivos tras ordenar y deduplicar.")
        mascara_huecos = mismo_peaton & (delta_frames > 1)
        huecos = int(mascara_huecos.sum())
        frames_faltantes = int(np.sum(delta_frames[mascara_huecos] - 1)) if huecos else 0
        return huecos, frames_faltantes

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
        velocidad = np.hypot(np.diff(x), np.diff(y)) / np.where(mismo_peaton, dt, np.inf)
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
        # el recorrido secuencial va con listas de Python: es mucho mas rapido que indexar
        # arreglos de NumPy elemento por elemento
        vmax, hipot = self.velocidad_max, math.hypot
        for p in peatones:
            ini, fin = int(inicios[p]), int(fines[p])
            f, xs, ys = frames[ini:fin].tolist(), x[ini:fin].tolist(), y[ini:fin].tolist()
            ultimo = 0
            for i in range(1, fin - ini):
                if hipot(xs[i] - xs[ultimo], ys[i] - ys[ultimo]) / ((f[i] - f[ultimo]) / fps) > vmax:
                    mascara[ini + i] = False
                else:
                    ultimo = i
        return mascara