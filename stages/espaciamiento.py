"""Etapa de análisis de espaciamiento local mediante K vecinos más cercanos (cKDTree).

Para cada observación (peatón, frame) calcula las distancias euclidianas 2D a los
K peatones más cercanos (K = 10 por defecto) presentes en el mismo frame:

    s_i = sqrt((x - x_i)^2 + (y - y_i)^2)
    s_bar_K = (1 / K) * sum_{i=1..K} s_i

Geometría y condiciones de borde del corredor:
  - Se utiliza distancia euclidiana directa sin condiciones periódicas (`boxsize=None`),
    ya que las paredes laterales (x = ±2.5 m) son barreras físicas y la entrada/salida
    en y no son adyacentes: introducir periodicidad crearía vecinos artificiales.
  - El árbol cKDTree se construye con TODOS los peatones observados en el frame para
    no truncar vecindarios cerca de los límites de la zona de medición, pero solo se
    conservan como observaciones objetivo los peatones dentro de la región interior
    bien cubierta por la cámara (x en [corredor.x_min, corredor.x_max] e y en
    [corredor.y_min, corredor.y_max]), mitigando el sesgo de borde en los extremos.
  - Los frames con menos de K + 1 peatones observados se excluyen (no existen K vecinos).

Emparejamiento temporal compatible (s_bar_K, v):
  - Cada observación (id_peaton, frame) se empareja con el tramo de `exp.cinematica`
    del mismo peatón que inicia en `frame_ini == frame`, preservando causalidad y
    compatibilidad temporal exacta entre el espaciamiento observado y la rapidez v.
"""

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from models.corredor import Corredor
from models.experimento import Experimento
from pipeline.contexto import ContextoPipeline
from pipeline.etapa import EtapaPipeline
from pipeline.paralelo import guardar_csvs

# separacion en m entre frames dentro del arbol (mayor que cualquier distancia dentro del corredor)
SEPARACION_FRAMES = 1.0e4

ARCHIVO_RESUMEN_ESPACIAMIENTO = "espaciamiento_resumen.csv"
CARPETA_ESPACIAMIENTO = "espaciamiento"

COLUMNAS_ESPACIAMIENTO = [
    "id_peaton",
    "frame",
    "tiempo_s",
    "x",
    "y",
    "n_peatones_frame",
    "s_mean",
    "s_min",
    "s_max",
    "v",
    "v_suav",
    "t_v",
    "dt",
]

COLUMNAS_RESUMEN_ESPACIAMIENTO = [
    "experimento",
    "k_vecinos",
    "n_observaciones_validas",
    "n_frames_evaluados",
    "n_frames_excluidos_pocos_peatones",
    "n_obs_fuera_zona_objetivo",
    "s_mean_media",
    "s_mean_mediana",
    "s_mean_std",
    "s_mean_q1",
    "s_mean_q3",
    "s_mean_min",
    "s_mean_max",
    "v_media",
    "correlacion_pearson_s_v",
]


def _tabla_espaciamiento_vacia() -> pd.DataFrame:
    return pd.DataFrame({c: pd.Series(dtype="float64") for c in COLUMNAS_ESPACIAMIENTO})


class AnalisisEspaciamiento(EtapaPipeline[list[Experimento], list[Experimento]]):
    """Calcula el espaciamiento medio a los K vecinos más cercanos por peatón y frame."""

    def __init__(
        self,
        corredor: Corredor | None = None,
        solo_en_corredor: bool = True,
        exportar_detalle: bool = True,
    ) -> None:
        self.corredor = corredor or Corredor()
        self.solo_en_corredor = solo_en_corredor
        self.exportar_detalle = exportar_detalle
        self.resumen = pd.DataFrame(columns=COLUMNAS_RESUMEN_ESPACIAMIENTO)

    def ejecutar(
        self,
        experimentos: list[Experimento],
        contexto: ContextoPipeline,
    ) -> list[Experimento]:
        k = contexto.k_vecinos
        col_suav = f"v_suav_k{contexto.ventana_suavizado}"
        filas_resumen: list[dict[str, Any]] = []

        for exp in experimentos:
            if exp.cinematica is None:
                raise ValueError(
                    f"{exp.nombre}: falta exp.cinematica; ejecuta AnalisisCinematico "
                    "antes de AnalisisEspaciamiento."
                )
            fps = exp.fps_efectivo(contexto.fps)
            datos = exp.tabla_datos()
            tabla_esp, diag = self._calcular_espaciamiento_experimento(
                datos=datos,
                cinematica=exp.cinematica,
                fps=fps,
                k=k,
                col_suav=col_suav,
            )
            exp.espaciamiento = tabla_esp
            fila = self._resumir_experimento(exp.nombre, k, tabla_esp, diag)
            filas_resumen.append(fila)
            print(
                f"  {exp.nombre}: espaciamiento (K={k}) con {fila['n_observaciones_validas']} pares (s̄, v) | "
                f"s̄ media={fila['s_mean_media']:.3f} m (mediana {fila['s_mean_mediana']:.3f} m), "
                f"r(s̄, v)={fila['correlacion_pearson_s_v']:.3f} | "
                f"frames excluidos (<{k + 1} peatones)={fila['n_frames_excluidos_pocos_peatones']}"
            )

        self.resumen = pd.DataFrame(filas_resumen, columns=COLUMNAS_RESUMEN_ESPACIAMIENTO)

        if contexto.ruta_salida is not None:
            salida = Path(contexto.ruta_salida)
            salida.mkdir(parents=True, exist_ok=True)
            ruta_resumen = salida / ARCHIVO_RESUMEN_ESPACIAMIENTO
            self.resumen.to_csv(ruta_resumen, index=False, float_format="%.6f")
            print(f"  {ARCHIVO_RESUMEN_ESPACIAMIENTO} guardado en {ruta_resumen}")

            if self.exportar_detalle:
                con_esp = [exp for exp in experimentos if exp.espaciamiento is not None and not exp.espaciamiento.empty]
                if con_esp:
                    carpeta = salida / CARPETA_ESPACIAMIENTO
                    carpeta.mkdir(parents=True, exist_ok=True)
                    # escribir 9 CSV de ~200 mil filas es lo mas lento de la etapa: va en procesos
                    guardar_csvs([
                        (exp.espaciamiento, carpeta / f"{exp.nombre}.csv", {"index": False, "float_format": "%.6f"})
                        for exp in con_esp
                    ])
                    print(f"  {CARPETA_ESPACIAMIENTO}/: {len(con_esp)} archivos exportados")

        return experimentos

    def _calcular_espaciamiento_experimento(
        self,
        datos: pd.DataFrame,
        cinematica: pd.DataFrame,
        fps: float,
        k: int,
        col_suav: str,
    ) -> tuple[pd.DataFrame, dict[str, int]]:
        """Calcula s_mean por frame con cKDTree y lo empareja con la cinemática del mismo peatón."""
        diag = {
            "n_frames_evaluados": 0,
            "n_frames_excluidos_pocos_peatones": 0,
            "n_obs_fuera_zona_objetivo": 0,
        }
        if datos.empty or cinematica.empty:
            return _tabla_espaciamiento_vacia(), diag

        # ordenar por frame para recorrer grupos contiguos con NumPy sin overhead de groupby
        por_frame = datos[["id_peaton", "frame", "x", "y"]].sort_values(
            ["frame", "id_peaton"], kind="stable"
        )
        frames = por_frame["frame"].to_numpy()
        ids = por_frame["id_peaton"].to_numpy()
        xs = por_frame["x"].to_numpy(dtype=float)
        ys = por_frame["y"].to_numpy(dtype=float)

        if self.solo_en_corredor:
            en_zona = (
                (xs >= self.corredor.x_min)
                & (xs <= self.corredor.x_max)
                & (ys >= self.corredor.y_min)
                & (ys <= self.corredor.y_max)
            )
        else:
            en_zona = np.ones(len(frames), dtype=bool)

        cortes = np.flatnonzero(frames[1:] != frames[:-1]) + 1
        inicios = np.concatenate(([0], cortes))
        fines = np.concatenate((cortes, [len(frames)]))

        # Todos los frames se resuelven con un solo arbol: a cada punto se le agrega una tercera
        # coordenada = indice de su frame * SEPARACION_FRAMES. Como la separacion es mayor que
        # cualquier distancia dentro del corredor, los K+1 vecinos mas cercanos de un punto son
        # siempre del mismo frame (los frames con menos de K+1 peatones ya se sacan antes), y
        # las distancias salen identicas a hacer un arbol por frame.
        min_peatones = k + 1
        n_por_frame = fines - inicios
        grupo = np.repeat(np.arange(len(inicios)), n_por_frame)
        frame_suficiente = n_por_frame >= min_peatones
        fila_valida = frame_suficiente[grupo]
        diag["n_frames_excluidos_pocos_peatones"] = int((~frame_suficiente).sum())
        diag["n_obs_fuera_zona_objetivo"] = int((~en_zona & fila_valida).sum())

        objetivo = en_zona & fila_valida
        diag["n_frames_evaluados"] = int((np.bincount(grupo[objetivo], minlength=len(inicios)) > 0).sum())
        if not objetivo.any():
            return _tabla_espaciamiento_vacia(), diag

        coords = np.column_stack((xs, ys, grupo * SEPARACION_FRAMES))
        arbol = cKDTree(coords[fila_valida])
        # la columna 0 es el propio peaton (distancia 0); las columnas 1..K son los K vecinos
        distancias, _ = arbol.query(coords[objetivo], k=min_peatones, workers=-1)
        vecinos = distancias[:, 1:]

        out_ids = [ids[objetivo]]
        out_frames = [frames[objetivo]]
        out_x = [xs[objetivo]]
        out_y = [ys[objetivo]]
        out_n_frame = [n_por_frame[grupo[objetivo]].astype("int64")]
        out_s_mean = [np.mean(vecinos, axis=1)]
        out_s_min = [vecinos[:, 0]]
        out_s_max = [vecinos[:, -1]]

        esp_df = pd.DataFrame({
            "id_peaton": np.concatenate(out_ids),
            "frame": np.concatenate(out_frames),
            "x": np.concatenate(out_x),
            "y": np.concatenate(out_y),
            "n_peatones_frame": np.concatenate(out_n_frame),
            "s_mean": np.concatenate(out_s_mean),
            "s_min": np.concatenate(out_s_min),
            "s_max": np.concatenate(out_s_max),
        })
        esp_df["tiempo_s"] = esp_df["frame"].to_numpy(dtype=float) / fps

        # emparejamiento temporal compatible por (id_peaton, frame == frame_ini)
        cols_cin = ["id_peaton", "frame_ini", "v", "t_v", "dt"]
        if col_suav in cinematica.columns:
            cols_cin.append(col_suav)
        cin_sel = cinematica[cols_cin].rename(
            columns={"frame_ini": "frame", col_suav: "v_suav"}
        )
        if "v_suav" not in cin_sel.columns:
            cin_sel["v_suav"] = np.nan

        combinada = esp_df.merge(cin_sel, on=["id_peaton", "frame"], how="inner")
        finitos = (
            np.isfinite(combinada["s_mean"].to_numpy(dtype=float))
            & np.isfinite(combinada["v"].to_numpy(dtype=float))
            & (combinada["s_mean"].to_numpy(dtype=float) > 0.0)
        )
        combinada = (
            combinada[finitos]
            .sort_values(["frame", "id_peaton"], kind="stable")
            .reset_index(drop=True)
        )
        return combinada[COLUMNAS_ESPACIAMIENTO], diag

    @staticmethod
    def _resumir_experimento(
        nombre: str,
        k: int,
        tabla: pd.DataFrame,
        diag: dict[str, int],
    ) -> dict[str, Any]:
        n = int(len(tabla))
        if n == 0:
            return {
                "experimento": nombre,
                "k_vecinos": k,
                "n_observaciones_validas": 0,
                "n_frames_evaluados": diag["n_frames_evaluados"],
                "n_frames_excluidos_pocos_peatones": diag["n_frames_excluidos_pocos_peatones"],
                "n_obs_fuera_zona_objetivo": diag["n_obs_fuera_zona_objetivo"],
                "s_mean_media": float("nan"),
                "s_mean_mediana": float("nan"),
                "s_mean_std": float("nan"),
                "s_mean_q1": float("nan"),
                "s_mean_q3": float("nan"),
                "s_mean_min": float("nan"),
                "s_mean_max": float("nan"),
                "v_media": float("nan"),
                "correlacion_pearson_s_v": float("nan"),
            }

        s = tabla["s_mean"].to_numpy(dtype=float)
        v = tabla["v"].to_numpy(dtype=float)
        q1, q3 = [float(x) for x in np.percentile(s, [25, 75])]
        if n >= 2 and np.std(s) > 1e-12 and np.std(v) > 1e-12:
            corr = float(np.corrcoef(s, v)[0, 1])
        else:
            corr = float("nan")
        return {
            "experimento": nombre,
            "k_vecinos": k,
            "n_observaciones_validas": n,
            "n_frames_evaluados": diag["n_frames_evaluados"],
            "n_frames_excluidos_pocos_peatones": diag["n_frames_excluidos_pocos_peatones"],
            "n_obs_fuera_zona_objetivo": diag["n_obs_fuera_zona_objetivo"],
            "s_mean_media": float(np.mean(s)),
            "s_mean_mediana": float(np.median(s)),
            "s_mean_std": float(np.std(s, ddof=1)) if n >= 2 else float("nan"),
            "s_mean_q1": q1,
            "s_mean_q3": q3,
            "s_mean_min": float(np.min(s)),
            "s_mean_max": float(np.max(s)),
            "v_media": float(np.mean(v)),
            "correlacion_pearson_s_v": corr,
        }