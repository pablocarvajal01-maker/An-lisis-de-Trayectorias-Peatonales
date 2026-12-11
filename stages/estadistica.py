"""Etapa de estadística descriptiva e identificación de valores atípicos por IQR.

Calcula para cada experimento los indicadores descriptivos de rapidez solicitados
(media, mediana, mínimo, máximo, varianza muestral, desviación estándar muestral,
Q1, Q3, IQR y percentiles 10 y 90) en dos unidades de análisis:

  - instantanea: rapideces por tramo v_i de experimento.cinematica
  - por_peaton:  velocidad media individual de experimento.cinematica_peaton

Mantener ambas unidades permite justificar explícitamente la elección de unidad de
análisis (las observaciones instantáneas ponderan más a los peatones que permanecen
más tiempo en el corredor, mientras que el resumen por peatón da igual peso a cada
individuo).

Además identifica observaciones potencialmente atípicas mediante el criterio de
rango intercuartílico (v < Q1 - 1.5*IQR o v > Q3 + 1.5*IQR) SIN eliminarlas:
agrega banderas booleanas a experimento.cinematica y experimento.cinematica_peaton
y genera tablas de resumen para analizar si corresponden a errores de medición,
detenciones por congestión o desplazamientos rápidos legítimos.
"""

import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from models.experimento import Experimento
from pipeline.contexto import ContextoPipeline
from pipeline.etapa import EtapaPipeline

ARCHIVO_ESTADISTICA = "estadistica_velocidades.csv"
ARCHIVO_ATIPICOS = "atipicos_iqr.csv"

COLUMNAS_MARCA_ATIPICOS = ("atipico_iqr_bajo", "atipico_iqr_alto", "es_atipico_iqr")

COLUMNAS_ESTADISTICA = [
    "experimento",
    "unidad_analisis",
    "n",
    "media",
    "mediana",
    "min",
    "max",
    "varianza",
    "desviacion_estandar",
    "q1",
    "q3",
    "iqr",
    "p10",
    "p90",
    "limite_inferior_iqr",
    "limite_superior_iqr",
    "n_atipicos_bajos",
    "n_atipicos_altos",
    "n_atipicos_total",
    "pct_atipicos",
]

COLUMNAS_ATIPICOS = [
    "experimento",
    "unidad_analisis",
    "n_total",
    "q1",
    "q3",
    "iqr",
    "limite_inferior_iqr",
    "limite_superior_iqr",
    "n_atipicos_bajos",
    "n_atipicos_altos",
    "n_atipicos_total",
    "pct_atipicos",
    "n_peatones_con_atipicos",
    "pct_peatones_con_atipicos",
    "v_atipicos_min",
    "v_atipicos_mediana",
    "v_atipicos_max",
    "n_atipicos_con_hueco",
    "n_atipicos_detenidos",
    "n_atipicos_velocidad_alta",
]


class AnalisisEstadistico(EtapaPipeline[list[Experimento], list[Experimento]]):
    """Calcula estadística descriptiva e identifica atípicos IQR sin eliminar datos."""

    def __init__(
        self,
        factor_iqr: float = 1.5,
        umbral_detencion: float = 0.1,
        umbral_velocidad_alta: float = 2.5,
    ) -> None:
        for nombre, valor in (
            ("factor_iqr", factor_iqr),
            ("umbral_detencion", umbral_detencion),
            ("umbral_velocidad_alta", umbral_velocidad_alta),
        ):
            if isinstance(valor, bool) or not isinstance(valor, (int, float)) or not math.isfinite(valor) or valor <= 0:
                raise ValueError(f"{nombre} debe ser un número finito positivo, llegó: {valor!r}")
        self.factor_iqr = float(factor_iqr)
        self.umbral_detencion = float(umbral_detencion)
        self.umbral_velocidad_alta = float(umbral_velocidad_alta)
        self.resultados_estadistica = pd.DataFrame(columns=COLUMNAS_ESTADISTICA)
        self.resultados_atipicos = pd.DataFrame(columns=COLUMNAS_ATIPICOS)

    def ejecutar(
        self,
        experimentos: list[Experimento],
        contexto: ContextoPipeline,
    ) -> list[Experimento]:
        filas_estadistica: list[dict[str, Any]] = []
        filas_atipicos: list[dict[str, Any]] = []

        for exp in experimentos:
            if exp.cinematica is None or exp.cinematica_peaton is None:
                raise ValueError(
                    f"{exp.nombre}: falta la tabla cinemática; ejecuta AnalisisCinematico "
                    "antes de AnalisisEstadistico."
                )

            est_inst, atip_inst = self._analizar_tabla(
                experimento=exp.nombre,
                unidad="instantanea",
                tabla=exp.cinematica,
                columna_v="v",
            )
            est_peat, atip_peat = self._analizar_tabla(
                experimento=exp.nombre,
                unidad="por_peaton",
                tabla=exp.cinematica_peaton,
                columna_v="velocidad_media",
            )

            exp.estadistica_velocidades = pd.DataFrame([est_inst, est_peat], columns=COLUMNAS_ESTADISTICA)
            filas_estadistica.extend([est_inst, est_peat])
            filas_atipicos.extend([atip_inst, atip_peat])

            print(
                f"  {exp.nombre}: estadística v instantánea "
                f"(n={est_inst['n']}, media={est_inst['media']:.3f}, med={est_inst['mediana']:.3f}, "
                f"IQR={est_inst['iqr']:.3f}, atípicos={est_inst['n_atipicos_total']} "
                f"[{est_inst['pct_atipicos']:.2f}%]) | "
                f"por peatón (n={est_peat['n']}, media={est_peat['media']:.3f}, "
                f"med={est_peat['mediana']:.3f}, atípicos={est_peat['n_atipicos_total']} "
                f"[{est_peat['pct_atipicos']:.2f}%])"
            )

        self.resultados_estadistica = pd.DataFrame(filas_estadistica, columns=COLUMNAS_ESTADISTICA)
        self.resultados_atipicos = pd.DataFrame(filas_atipicos, columns=COLUMNAS_ATIPICOS)

        if contexto.ruta_salida is not None:
            salida = Path(contexto.ruta_salida)
            salida.mkdir(parents=True, exist_ok=True)
            ruta_est = salida / ARCHIVO_ESTADISTICA
            ruta_atip = salida / ARCHIVO_ATIPICOS
            self.resultados_estadistica.to_csv(ruta_est, index=False, float_format="%.6f")
            self.resultados_atipicos.to_csv(ruta_atip, index=False, float_format="%.6f")
            print(f"  {ARCHIVO_ESTADISTICA} guardado en {ruta_est}")
            print(f"  {ARCHIVO_ATIPICOS} guardado en {ruta_atip}")

        return experimentos

    def _analizar_tabla(
        self,
        experimento: str,
        unidad: str,
        tabla: pd.DataFrame,
        columna_v: str,
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        """Calcula indicadores descriptivos, marca atípicos sin eliminar y resume diagnósticos."""
        if tabla.empty:
            for col in COLUMNAS_MARCA_ATIPICOS:
                tabla[col] = pd.Series(dtype="bool")
            return self._fila_vacia_estadistica(experimento, unidad), self._fila_vacia_atipicos(experimento, unidad)

        serie = tabla[columna_v].astype(float)
        validos = serie[np.isfinite(serie.to_numpy(dtype=float))]
        n = int(len(validos))
        if n == 0:
            for col in COLUMNAS_MARCA_ATIPICOS:
                tabla[col] = np.zeros(len(tabla), dtype=bool)
            return self._fila_vacia_estadistica(experimento, unidad), self._fila_vacia_atipicos(experimento, unidad)

        valores = validos.to_numpy(dtype=float)
        media = float(np.mean(valores))
        mediana = float(np.median(valores))
        minimo = float(np.min(valores))
        maximo = float(np.max(valores))
        # varianza y desviacion muestrales (ddof=1), estandar en estadistica descriptiva
        varianza = float(np.var(valores, ddof=1)) if n >= 2 else float("nan")
        desv_std = float(np.std(valores, ddof=1)) if n >= 2 else float("nan")
        p10, q1, q3, p90 = [float(x) for x in np.percentile(valores, [10, 25, 75, 90])]
        iqr = q3 - q1
        lim_inf = q1 - self.factor_iqr * iqr
        lim_sup = q3 + self.factor_iqr * iqr

        arr_completo = serie.to_numpy(dtype=float)
        es_finito = np.isfinite(arr_completo)
        bajos = es_finito & (arr_completo < lim_inf)
        altos = es_finito & (arr_completo > lim_sup)
        atipicos = bajos | altos

        # marca sin eliminar ninguna observacion
        tabla["atipico_iqr_bajo"] = bajos
        tabla["atipico_iqr_alto"] = altos
        tabla["es_atipico_iqr"] = atipicos

        n_bajos = int(bajos.sum())
        n_altos = int(altos.sum())
        n_total_atip = int(atipicos.sum())
        pct_atip = 100.0 * n_total_atip / n

        estadistica = {
            "experimento": experimento,
            "unidad_analisis": unidad,
            "n": n,
            "media": media,
            "mediana": mediana,
            "min": minimo,
            "max": maximo,
            "varianza": varianza,
            "desviacion_estandar": desv_std,
            "q1": q1,
            "q3": q3,
            "iqr": iqr,
            "p10": p10,
            "p90": p90,
            "limite_inferior_iqr": lim_inf,
            "limite_superior_iqr": lim_sup,
            "n_atipicos_bajos": n_bajos,
            "n_atipicos_altos": n_altos,
            "n_atipicos_total": n_total_atip,
            "pct_atipicos": pct_atip,
        }

        diagnostico = self._resumir_atipicos(
            experimento=experimento,
            unidad=unidad,
            tabla=tabla,
            valores=arr_completo,
            atipicos=atipicos,
            n_total=n,
            q1=q1,
            q3=q3,
            iqr=iqr,
            lim_inf=lim_inf,
            lim_sup=lim_sup,
            n_bajos=n_bajos,
            n_altos=n_altos,
            pct_atip=pct_atip,
        )
        return estadistica, diagnostico

    def _resumir_atipicos(
        self,
        experimento: str,
        unidad: str,
        tabla: pd.DataFrame,
        valores: np.ndarray,
        atipicos: np.ndarray,
        n_total: int,
        q1: float,
        q3: float,
        iqr: float,
        lim_inf: float,
        lim_sup: float,
        n_bajos: int,
        n_altos: int,
        pct_atip: float,
    ) -> dict[str, Any]:
        n_total_atip = int(atipicos.sum())
        total_peatones = int(tabla["id_peaton"].nunique()) if "id_peaton" in tabla.columns else 0
        if n_total_atip > 0:
            v_atip = valores[atipicos]
            v_min = float(np.min(v_atip))
            v_med = float(np.median(v_atip))
            v_max = float(np.max(v_atip))
            n_peat_atip = (
                int(tabla.loc[atipicos, "id_peaton"].nunique()) if "id_peaton" in tabla.columns else 0
            )
            n_detenidos = int(np.sum(v_atip < self.umbral_detencion))
            n_alta = int(np.sum(v_atip > self.umbral_velocidad_alta))
            if "frame_ini" in tabla.columns and "frame_fin" in tabla.columns:
                con_hueco = (tabla["frame_fin"].to_numpy() - tabla["frame_ini"].to_numpy()) > 1
                n_hueco = int(np.sum(atipicos & con_hueco))
            else:
                n_hueco = 0
        else:
            v_min = float("nan")
            v_med = float("nan")
            v_max = float("nan")
            n_peat_atip = 0
            n_detenidos = 0
            n_alta = 0
            n_hueco = 0

        pct_peat_atip = 100.0 * n_peat_atip / total_peatones if total_peatones > 0 else 0.0
        return {
            "experimento": experimento,
            "unidad_analisis": unidad,
            "n_total": n_total,
            "q1": q1,
            "q3": q3,
            "iqr": iqr,
            "limite_inferior_iqr": lim_inf,
            "limite_superior_iqr": lim_sup,
            "n_atipicos_bajos": n_bajos,
            "n_atipicos_altos": n_altos,
            "n_atipicos_total": n_total_atip,
            "pct_atipicos": pct_atip,
            "n_peatones_con_atipicos": n_peat_atip,
            "pct_peatones_con_atipicos": pct_peat_atip,
            "v_atipicos_min": v_min,
            "v_atipicos_mediana": v_med,
            "v_atipicos_max": v_max,
            "n_atipicos_con_hueco": n_hueco,
            "n_atipicos_detenidos": n_detenidos,
            "n_atipicos_velocidad_alta": n_alta,
        }

    @staticmethod
    def _fila_vacia_estadistica(experimento: str, unidad: str) -> dict[str, Any]:
        return {
            "experimento": experimento,
            "unidad_analisis": unidad,
            "n": 0,
            "media": float("nan"),
            "mediana": float("nan"),
            "min": float("nan"),
            "max": float("nan"),
            "varianza": float("nan"),
            "desviacion_estandar": float("nan"),
            "q1": float("nan"),
            "q3": float("nan"),
            "iqr": float("nan"),
            "p10": float("nan"),
            "p90": float("nan"),
            "limite_inferior_iqr": float("nan"),
            "limite_superior_iqr": float("nan"),
            "n_atipicos_bajos": 0,
            "n_atipicos_altos": 0,
            "n_atipicos_total": 0,
            "pct_atipicos": 0.0,
        }

    @staticmethod
    def _fila_vacia_atipicos(experimento: str, unidad: str) -> dict[str, Any]:
        return {
            "experimento": experimento,
            "unidad_analisis": unidad,
            "n_total": 0,
            "q1": float("nan"),
            "q3": float("nan"),
            "iqr": float("nan"),
            "limite_inferior_iqr": float("nan"),
            "limite_superior_iqr": float("nan"),
            "n_atipicos_bajos": 0,
            "n_atipicos_altos": 0,
            "n_atipicos_total": 0,
            "pct_atipicos": 0.0,
            "n_peatones_con_atipicos": 0,
            "pct_peatones_con_atipicos": 0.0,
            "v_atipicos_min": float("nan"),
            "v_atipicos_mediana": float("nan"),
            "v_atipicos_max": float("nan"),
            "n_atipicos_con_hueco": 0,
            "n_atipicos_detenidos": 0,
            "n_atipicos_velocidad_alta": 0,
        }
