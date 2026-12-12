"""Métricas locales por zona del corredor y grilla espacial calculadas con Pandas y NumPy.

Divide el corredor en tramos y para cada tramo mide:
  - cuántos peatones lo cruzan completo
  - su velocidad media de avance dentro del tramo en m/s
  - cuánto tardan en cruzarlo en s

También ofrece `calcular_grilla_ocupacion` (agregación 2D con NumPy) para distinguir
frecuencia acumulada de observaciones, densidad media temporal y densidad instantánea
en el frame de máxima ocupación.
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd

from models.corredor import Corredor, Zona
from models.experimento import Experimento
from pipeline.contexto import ContextoPipeline
from pipeline.etapa import EtapaPipeline


@dataclass(frozen=True)
class GrillaOcupacion:
    """Resultado de la agregación espacial 2D con NumPy sobre el corredor."""

    x_bordes: np.ndarray
    y_bordes: np.ndarray
    resolucion: float
    n_frames: int
    frame_pico: int
    n_peatones_pico: int
    frecuencia: np.ndarray
    densidad_media: np.ndarray
    densidad_instantanea_pico: np.ndarray

    def a_dataframe(self, experimento: str) -> pd.DataFrame:
        """Convierte las celdas ocupadas (frecuencia > 0) a un DataFrame exportable."""
        x_centros = (self.x_bordes[:-1] + self.x_bordes[1:]) / 2.0
        y_centros = (self.y_bordes[:-1] + self.y_bordes[1:]) / 2.0
        ix, iy = np.nonzero(self.frecuencia > 0)
        if len(ix) == 0:
            return pd.DataFrame(columns=[
                "experimento", "x_centro", "y_centro", "resolucion_m",
                "frecuencia_acumulada", "densidad_media_temporal",
                "densidad_instantanea_pico", "frame_pico",
            ])
        return pd.DataFrame({
            "experimento": experimento,
            "x_centro": x_centros[ix],
            "y_centro": y_centros[iy],
            "resolucion_m": float(self.resolucion),
            "frecuencia_acumulada": self.frecuencia[ix, iy].astype(int),
            "densidad_media_temporal": self.densidad_media[ix, iy].astype(float),
            "densidad_instantanea_pico": self.densidad_instantanea_pico[ix, iy].astype(float),
            "frame_pico": int(self.frame_pico),
        })


def calcular_grilla_ocupacion(
    datos: pd.DataFrame,
    corredor: Corredor,
    resolucion: float,
) -> GrillaOcupacion:
    """Agrega observaciones en una cuadrícula 2D con NumPy (`np.histogram2d`).

    Distingue explícitamente:
      - frecuencia: cantidad acumulada de observaciones registradas en cada celda [obs/celda]
      - densidad_media: frecuencia / (n_frames * area_celda) [p/m²]
      - densidad_instantanea_pico: densidad en el frame con mayor cantidad de peatones [p/m²]
    """
    res = float(resolucion)
    x_bordes = np.arange(np.floor((corredor.x_min - 0.5) / res), np.ceil((corredor.x_max + 0.5) / res) + 1) * res
    y_bordes = np.arange(np.floor((corredor.y_min - 2.0) / res), np.ceil((corredor.y_max + 2.0) / res) + 1) * res
    forma = (len(x_bordes) - 1, len(y_bordes) - 1)
    if datos.empty:
        ceros = np.zeros(forma, dtype=float)
        return GrillaOcupacion(
            x_bordes=x_bordes,
            y_bordes=y_bordes,
            resolucion=res,
            n_frames=0,
            frame_pico=0,
            n_peatones_pico=0,
            frecuencia=ceros,
            densidad_media=ceros.copy(),
            densidad_instantanea_pico=ceros.copy(),
        )

    xs = datos["x"].to_numpy(dtype=float)
    ys = datos["y"].to_numpy(dtype=float)
    frames = datos["frame"].to_numpy()
    n_frames = max(1, int(frames.max() - frames.min() + 1))
    area_celda = res * res

    frecuencia, _, _ = np.histogram2d(xs, ys, bins=[x_bordes, y_bordes])
    densidad_media = frecuencia / (n_frames * area_celda)

    frames_unicos, conteos = np.unique(frames, return_counts=True)
    idx_pico = int(np.argmax(conteos))
    frame_pico = int(frames_unicos[idx_pico])
    n_peatones_pico = int(conteos[idx_pico])
    en_pico = frames == frame_pico
    cuentas_pico, _, _ = np.histogram2d(xs[en_pico], ys[en_pico], bins=[x_bordes, y_bordes])
    densidad_instantanea_pico = cuentas_pico / area_celda

    return GrillaOcupacion(
        x_bordes=x_bordes,
        y_bordes=y_bordes,
        resolucion=res,
        n_frames=n_frames,
        frame_pico=frame_pico,
        n_peatones_pico=n_peatones_pico,
        frecuencia=frecuencia,
        densidad_media=densidad_media,
        densidad_instantanea_pico=densidad_instantanea_pico,
    )


class AnalisisEspacial(EtapaPipeline[list[Experimento], list[Experimento]]):
    """Divide el corredor en zonas y calcula métricas locales en cada una."""

    def __init__(
        self,
        corredor: Corredor | None = None,
        num_zonas: int = 4,
    ) -> None:
        self.corredor = corredor or Corredor()
        self.num_zonas = num_zonas

    def ejecutar(
        self,
        experimentos: list[Experimento],
        contexto: ContextoPipeline,
    ) -> list[Experimento]:
        """Calcula las métricas por zona de cada experimento."""
        for exp in experimentos:
            fps = exp.fps_efectivo(contexto.fps)
            datos = exp.tabla_datos()
            sentido = self._sentido_de_avance(datos)
            zonas = self.corredor.dividir_en_zonas(self.num_zonas, sentido)
            rango_y = (
                datos.groupby("id_peaton", sort=False)["y"].agg(y_min="min", y_max="max")
                if not datos.empty
                else pd.DataFrame(columns=["y_min", "y_max"])
            )
            resultados = [self._analizar_zona(zona, datos, rango_y, fps) for zona in zonas]
            exp.zonas = pd.DataFrame(resultados)
            exp.resultados_colectivos["sentido_avance"] = sentido
            exp.resultados_colectivos["zonas"] = resultados

            flecha = "y+" if sentido > 0 else "y-"
            print(f"  {exp.nombre}: análisis espacial ({len(zonas)} zonas, avance hacia {flecha})")
            for r in resultados:
                print(
                    f"    Zona {r['zona']} [y {r['y_entrada']:+.1f} -> {r['y_salida']:+.1f} m]: "
                    f"{r['peatones']:4d} peatones | v = {r['velocidad_media']:.2f} m/s | "
                    f"cruce = {r['tiempo_medio_cruce']:.2f} s (mediana {r['tiempo_mediano_cruce']:.2f} s)"
                )
        return experimentos

    @staticmethod
    def _sentido_de_avance(datos: pd.DataFrame) -> int:
        """+1 si la mayoría avanza hacia y positivo, -1 si hacia y negativo."""
        if datos.empty:
            return 1
        extremos = datos.groupby("id_peaton", sort=False)["y"].agg(y_ini="first", y_fin="last")
        suben = int((extremos["y_fin"] > extremos["y_ini"]).sum())
        return 1 if suben >= len(extremos) / 2 else -1

    @staticmethod
    def _analizar_zona(
        zona: Zona,
        datos: pd.DataFrame,
        rango_y: pd.DataFrame,
        fps: float,
    ) -> dict[str, float]:
        """Resume los cruces completos de todos los peatones por una zona usando Pandas/NumPy."""
        if datos.empty or rango_y.empty:
            return AnalisisEspacial._zona_vacia(zona)

        ids_cruzan = rango_y.index[
            (rango_y["y_min"] <= zona.y_bajo) & (rango_y["y_max"] >= zona.y_alto)
        ]
        if len(ids_cruzan) == 0:
            return AnalisisEspacial._zona_vacia(zona)

        en_zona = datos[
            datos["id_peaton"].isin(ids_cruzan)
            & (datos["y"] >= zona.y_bajo)
            & (datos["y"] < zona.y_alto)
        ]
        if en_zona.empty:
            return AnalisisEspacial._zona_vacia(zona)

        resumen = en_zona.groupby("id_peaton", sort=False).agg(
            n=("frame", "size"),
            frame_ini=("frame", "first"),
            frame_fin=("frame", "last"),
            y_ini=("y", "first"),
            y_fin=("y", "last"),
        )
        resumen = resumen[resumen["n"] >= 2]
        if resumen.empty:
            return AnalisisEspacial._zona_vacia(zona)

        tiempos = (resumen["frame_fin"] - resumen["frame_ini"]).to_numpy(dtype=float) / fps
        validos = tiempos > 0.0
        if not validos.any():
            return AnalisisEspacial._zona_vacia(zona)

        tiempos = tiempos[validos]
        # velocidad en la dirección de avance (eje y), consistente con el Lab 1
        avances = np.abs((resumen["y_fin"] - resumen["y_ini"]).to_numpy(dtype=float)[validos])
        velocidades = avances / tiempos

        return {
            "zona": zona.numero,
            "y_entrada": zona.y_entrada,
            "y_salida": zona.y_salida,
            "peatones": int(len(tiempos)),
            "velocidad_media": float(np.mean(velocidades)),
            # ddof=0 para mantener consistencia exacta con la implementación del Lab 1
            "velocidad_desviacion": float(np.std(velocidades, ddof=0)),
            "tiempo_medio_cruce": float(np.mean(tiempos)),
            "tiempo_mediano_cruce": float(np.median(tiempos)),
        }

    @staticmethod
    def _zona_vacia(zona: Zona) -> dict[str, float]:
        return {
            "zona": zona.numero,
            "y_entrada": zona.y_entrada,
            "y_salida": zona.y_salida,
            "peatones": 0,
            "velocidad_media": 0.0,
            "velocidad_desviacion": 0.0,
            "tiempo_medio_cruce": 0.0,
            "tiempo_mediano_cruce": 0.0,
        }
