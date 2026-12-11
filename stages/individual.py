"""Etapa de análisis individual de los experimentos.

Ya no recorre las trayectorias del Lab 1 una por una: parte de las tablas que deja
AnalisisCinematico (exp.cinematica y exp.cinematica_peaton) y de exp.datos, y calcula
todo por peaton con groupby y operaciones sobre arreglos.

Detenciones: un tramo esta "quieto" si v_i < umbral_detencion. Una detencion es un conjunto
de tramos quietos seguidos del mismo peaton; empieza en el frame_ini del primer tramo quieto
y termina en el frame_fin del ultimo quieto. Las rachas que duran
menos que duracion_minima se descartan
"""

import numpy as np
import pandas as pd

from models.experimento import Experimento
from pipeline.contexto import ContextoPipeline
from pipeline.etapa import EtapaPipeline

COLUMNAS_INDIVIDUALES = [
    "pos_inicial_x", "pos_inicial_y", "pos_final_x", "pos_final_y",
    "tiempo_total", "distancia_total", "desplazamiento",
    "velocidad_media", "velocidad_maxima", "eficiencia",
    "tiempo_detenido", "n_detenciones", "pct_tiempo_detenido",
]
COLUMNAS_DETENCION = ["id_peaton", "frame_ini", "frame_fin", "duracion"]


class AnalisisIndividual(EtapaPipeline[list[Experimento], list[Experimento]]):
    """Indicadores por peaton (posiciones, tiempos, velocidades, eficiencia y detenciones)."""

    def __init__(self, umbral_detencion: float = 0.1, duracion_minima: float = 0.5) -> None:
        # Velocidad en m/s bajo la cual se considera que el peatón está detenido
        self.umbral_detencion = umbral_detencion
        # duracion minima en s pa contar una detencion; menos que eso es ruido del tracking o un paso lento
        self.duracion_minima = duracion_minima

    def ejecutar(
        self,
        experimentos: list[Experimento],
        contexto: ContextoPipeline,
    ) -> list[Experimento]:
        """Analiza los peatones de cada experimento."""
        for exp in experimentos:
            if exp.cinematica is None or exp.cinematica_peaton is None:
                raise ValueError(
                    f"{exp.nombre}: falta la cinemática, AnalisisCinematico tiene que ir antes."
                )
            # cada archivo puede traer su fps, si no se usa el del contexto
            fps = exp.fps_efectivo(contexto.fps)
            detenciones = self.detectar_detenciones(exp.cinematica, fps)
            tabla = self.calcular_indicadores(exp.datos, exp.cinematica_peaton, detenciones, fps)

            exp.detenciones = detenciones
            exp.individual = tabla
            # el resto del pipeline (colectivo, exportacion) todavia lee el dict del Lab 1
            exp.resultados_individuales = {
                int(id_peaton): {c: float(fila[c]) for c in COLUMNAS_INDIVIDUALES}
                for id_peaton, fila in tabla.iterrows()
            }
            print(
                f"  {exp.nombre}: análisis individual completado para {len(tabla)} peatones "
                f"({len(detenciones)} detenciones)."
            )

        return experimentos

    def detectar_detenciones(self, tramos: pd.DataFrame, fps: float) -> pd.DataFrame:
        """Una fila por detencion: id_peaton, frame_ini, frame_fin, duracion [s]."""
        if tramos.empty:
            return pd.DataFrame({c: pd.Series(dtype="float64") for c in COLUMNAS_DETENCION})

        ids = tramos["id_peaton"].to_numpy()
        quieto = tramos["v"].to_numpy() < self.umbral_detencion

        # una racha empieza donde hay un tramo quieto y el anterior no lo es (o es de otro peaton)
        # y termina donde el siguiente no es quieto (o es de otro peaton)
        nuevo_peaton = np.r_[True, ids[1:] != ids[:-1]]
        fin_peaton = np.r_[ids[1:] != ids[:-1], True]
        quieto_ant = np.r_[False, quieto[:-1]]
        quieto_sig = np.r_[quieto[1:], False]
        inicio = quieto & (nuevo_peaton | ~quieto_ant)
        termino = quieto & (fin_peaton | ~quieto_sig)

        # inicios y terminos salen en el mismo orden, uno por racha
        frame_ini = tramos["frame_ini"].to_numpy()[inicio]
        frame_fin = tramos["frame_fin"].to_numpy()[termino]
        duracion = (frame_fin - frame_ini) / fps

        tabla = pd.DataFrame({
            "id_peaton": ids[inicio],
            "frame_ini": frame_ini,
            "frame_fin": frame_fin,
            "duracion": duracion,
        })
        # descartar las que duran menos que la duracion minima
        return tabla[tabla["duracion"] >= self.duracion_minima].reset_index(drop=True)

    @staticmethod
    def calcular_indicadores(
        datos: pd.DataFrame,
        resumen: pd.DataFrame,
        detenciones: pd.DataFrame,
        fps: float,
    ) -> pd.DataFrame:
        """Una fila por peaton (indice id_peaton) con las columnas de individual.csv."""
        grupos = datos.groupby("id_peaton", sort=True)
        primera = grupos[["frame", "x", "y"]].first()
        ultima = grupos[["frame", "x", "y"]].last()

        tabla = pd.DataFrame(index=primera.index)
        tabla["pos_inicial_x"] = primera["x"]
        tabla["pos_inicial_y"] = primera["y"]
        tabla["pos_final_x"] = ultima["x"]
        tabla["pos_final_y"] = ultima["y"]
        # tiempo entre la primera y la ultima observacion, igual que en el Lab 1
        tabla["tiempo_total"] = (ultima["frame"] - primera["frame"]) / fps

        # distancia y velocidad maxima vienen de la cinematica; un peaton con una sola
        # observacion no tiene tramos y queda en 0
        por_peaton = resumen.set_index("id_peaton")
        tabla["distancia_total"] = por_peaton["distancia_total"].reindex(tabla.index, fill_value=0.0)
        tabla["desplazamiento"] = np.hypot(
            tabla["pos_final_x"] - tabla["pos_inicial_x"],
            tabla["pos_final_y"] - tabla["pos_inicial_y"],
        )
        # si el tiempo es 0 (una sola observacion) la velocidad queda en 0, como en el Lab 1
        tabla["velocidad_media"] = np.where(
            tabla["tiempo_total"] > 0,
            tabla["distancia_total"] / tabla["tiempo_total"].where(tabla["tiempo_total"] > 0),
            0.0,
        )
        tabla["velocidad_maxima"] = por_peaton["velocidad_maxima"].reindex(tabla.index, fill_value=0.0)
        # E = D / Dr; si no se movio (Dr = 0) queda en 0 como en el Lab 1
        tabla["eficiencia"] = np.where(
            tabla["distancia_total"] > 0,
            tabla["desplazamiento"] / tabla["distancia_total"].where(tabla["distancia_total"] > 0),
            0.0,
        )

        por_detencion = detenciones.groupby("id_peaton")["duracion"]
        tabla["tiempo_detenido"] = por_detencion.sum().reindex(tabla.index, fill_value=0.0).astype(float)
        tabla["n_detenciones"] = por_detencion.size().reindex(tabla.index, fill_value=0).astype(float)
        tabla["pct_tiempo_detenido"] = np.where(
            tabla["tiempo_total"] > 0,
            100.0 * tabla["tiempo_detenido"] / tabla["tiempo_total"].where(tabla["tiempo_total"] > 0),
            0.0,
        )
        return tabla[COLUMNAS_INDIVIDUALES]