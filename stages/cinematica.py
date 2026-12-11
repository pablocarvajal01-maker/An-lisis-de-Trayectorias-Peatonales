"""Etapa de análisis cinemático vectorizado.

Trabaja sobre experimento.datos (ordenado por peaton y frame, como lo deja la validacion)
y arma dos tablas:

experimento.cinematica: una fila por tramo (par de observaciones consecutivas del mismo peaton)
  id_peaton, frame_ini, frame_fin
  dx, dy      desplazamiento del tramo [m]
  d           distancia del tramo, d_i = sqrt(dx^2 + dy^2) [m]
  dt          intervalo, dt_i = (frame_{i+1} - frame_i) / fps [s]
  v           rapidez del tramo, v_i = d_i / dt_i [m/s]
  t_v         instante asociado a v_i: el punto medio del tramo [s]

  a_t         variacion de la rapidez, (v_{i+1} - v_i) / (t_v_{i+1} - t_v_i) [m/s2]
              (aceleracion tangencial aproximada, no la aceleracion vectorial completa;
              queda en la fila i y es NaN en el ultimo tramo de cada peaton)
              
  v_suav_k{k} media movil hacia atras de k tramos, 1/k * sum_{j=0}^{k-1} v_{i-j};
              NaN mientras el peaton no junta k tramos, asi nunca mezcla peatones

experimento.cinematica_peaton: una fila por peaton con los resumenes del Lab 1
  (distancia total, tiempo total, velocidad media y maxima) mas la mediana de v.

Todo se calcula con diferencias entre arreglos de NumPy sobre la tabla completa: no hay
bucles por peaton. Las fronteras entre peatones se manejan con la mascara mismo_peaton.
"""

import numpy as np
import pandas as pd

from models.experimento import Experimento
from pipeline.contexto import ContextoPipeline
from pipeline.etapa import EtapaPipeline

COLUMNAS_TRAMO = ["id_peaton", "frame_ini", "frame_fin", "dx", "dy", "d", "dt", "v", "t_v", "a_t"]
COLUMNAS_PEATON = [
    "id_peaton", "n_tramos", "distancia_total", "tiempo_total",
    "velocidad_media", "velocidad_maxima", "velocidad_mediana",
]


def rapidez_por_tramo(datos: pd.DataFrame, fps: float) -> np.ndarray:
    """Solo v_i de cada tramo, en el orden de la tabla (peaton y frame)

    Es la misma operacion que Trayectoria.velocidades_tramos del Lab 1, sin nada extra;
    la usa el benchmark pa comparar bucle contra vectorizado en igualdad de condiciones
    """
    ids = datos["id_peaton"].to_numpy()
    mismo_peaton = ids[1:] == ids[:-1]
    frames = datos["frame"].to_numpy()
    x = datos["x"].to_numpy(dtype=float)
    y = datos["y"].to_numpy(dtype=float)
    dx = np.diff(x)[mismo_peaton]
    dy = np.diff(y)[mismo_peaton]
    dt = np.diff(frames)[mismo_peaton] / fps
    return np.hypot(dx, dy) / dt


class AnalisisCinematico(EtapaPipeline[list[Experimento], list[Experimento]]):
    """Calcula rapidez, aceleracion tangencial y suavizado por tramo y por peaton."""

    def __init__(self, ventanas_extra: tuple[int, ...] = (4, 32)) -> None:
        # ademas de la ventana de --ventana-suavizado se calculan estas, pa poder
        # comparar el efecto del tamaño de ventana 
        if any(isinstance(k, bool) or not isinstance(k, int) or k < 1 for k in ventanas_extra):
            raise ValueError(f"las ventanas deben ser enteros >= 1, llegó: {ventanas_extra!r}")
        self.ventanas_extra = tuple(ventanas_extra)

    def ejecutar(
        self,
        experimentos: list[Experimento],
        contexto: ContextoPipeline,
    ) -> list[Experimento]:
        ventanas = sorted({*self.ventanas_extra, contexto.ventana_suavizado})
        for exp in experimentos:
            fps = exp.fps_efectivo(contexto.fps)
            tramos = self.calcular_tramos(exp.datos, fps)
            self.agregar_suavizado(tramos, ventanas)
            exp.cinematica = tramos
            exp.cinematica_peaton = self.resumir_por_peaton(tramos)
            mediana = float(tramos["v"].median()) if not tramos.empty else 0.0
            print(
                f"  {exp.nombre}: cinemática de {len(tramos)} tramos "
                f"({len(exp.cinematica_peaton)} peatones), v mediana {mediana:.2f} m/s, "
                f"ventanas k = {ventanas}"
            )
        return experimentos

    @staticmethod
    def calcular_tramos(datos: pd.DataFrame, fps: float) -> pd.DataFrame:
        """Una fila por tramo; datos tiene que venir ordenado por id_peaton y frame."""
        if fps is None or not np.isfinite(fps) or fps <= 0:
            raise ValueError(f"fps debe ser un número finito positivo, llegó: {fps!r}")
        if len(datos) < 2:
            return pd.DataFrame({c: pd.Series(dtype="float64") for c in COLUMNAS_TRAMO})

        ids = datos["id_peaton"].to_numpy()
        frames = datos["frame"].to_numpy()
        x = datos["x"].to_numpy(dtype=float)
        y = datos["y"].to_numpy(dtype=float)

        # un tramo existe solo entre dos filas seguidas del mismo peaton
        mismo_peaton = ids[1:] == ids[:-1]
        ini = np.flatnonzero(mismo_peaton)
        fin = ini + 1

        delta_frames = frames[fin] - frames[ini]
        if np.any(delta_frames <= 0):
            raise ValueError("Hay tramos con intervalo temporal no positivo: los datos no vienen "
                             "ordenados por peaton y frame o tienen frames repetidos.")

        dx = x[fin] - x[ini]
        dy = y[fin] - y[ini]
        d = np.hypot(dx, dy)
        dt = delta_frames / fps
        v = d / dt
        # cada v_i se asocia al punto medio del tramo; con intervalos desiguales los
        # instantes de dos rapideces seguidas no estan separados por 1/fps
        t_v = (frames[ini] + frames[fin]) / (2.0 * fps)

        # a_t: diferencia de rapideces entre tramos seguidos del mismo peaton
        a_t = np.full(len(v), np.nan)
        if len(v) > 1:
            seguidos = ids[ini[1:]] == ids[ini[:-1]]
            dv = np.diff(v)
            dtv = np.diff(t_v)
            a_t[:-1] = np.where(seguidos, dv / np.where(seguidos, dtv, 1.0), np.nan)

        return pd.DataFrame({
            "id_peaton": ids[ini],
            "frame_ini": frames[ini],
            "frame_fin": frames[fin],
            "dx": dx, "dy": dy, "d": d, "dt": dt, "v": v, "t_v": t_v, "a_t": a_t,
        })

    @staticmethod
    def agregar_suavizado(tramos: pd.DataFrame, ventanas: list[int]) -> None:
        """Agrega v_suav_k{k} por cada ventana, sin mezclar peatones.

        Media movil con sumas acumuladas: suma de la ventana = S[i] - S[i-k]. Se usa la
        posicion de cada tramo dentro de su peaton (cumcount jeje) pa dejar NaN donde la
        ventana se saldria del peaton.
        """
        if tramos.empty:
            for k in ventanas:
                tramos[f"v_suav_k{k}"] = pd.Series(dtype="float64")
            return
        v = tramos["v"].to_numpy()
        acumulada = np.concatenate(([0.0], np.cumsum(v)))
        posicion = tramos.groupby("id_peaton").cumcount().to_numpy()
        indice = np.arange(len(v))
        for k in ventanas:
            suavizada = np.full(len(v), np.nan)
            completa = posicion >= k - 1
            i = indice[completa]
            suavizada[completa] = (acumulada[i + 1] - acumulada[i + 1 - k]) / k
            tramos[f"v_suav_k{k}"] = suavizada

    @staticmethod
    def resumir_por_peaton(tramos: pd.DataFrame) -> pd.DataFrame:
        if tramos.empty:
            return pd.DataFrame({c: pd.Series(dtype="float64") for c in COLUMNAS_PEATON})
        grupos = tramos.groupby("id_peaton", sort=True)
        resumen = grupos.agg(
            n_tramos=("v", "size"),
            distancia_total=("d", "sum"),
            tiempo_total=("dt", "sum"),
            velocidad_maxima=("v", "max"),
            velocidad_mediana=("v", "median"),
        )
        # velocidad media = distancia total / tiempo total (no el promedio de las v_i,
        # que pesaria igual un tramo de 1 frame que uno con frames faltantes)
        resumen["velocidad_media"] = np.where(
            resumen["tiempo_total"] > 0, resumen["distancia_total"] / resumen["tiempo_total"], 0.0
        )
        return resumen.reset_index()[COLUMNAS_PEATON]