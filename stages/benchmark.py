"""Etapa de comparacion entre la implementacion con bucles del Lab 1 y la vectorizada.

Operacion comparada: la rapidez de cada tramo, v_i = d_i / dt_i.
  bucle:        Trayectoria.velocidades_tramos del Lab 1, peaton por peaton y tramo por tramo
  vectorizado:  rapidez_por_tramo, diferencias de arreglos NumPy sobre la tabla completa
  etapa:        AnalisisCinematico.calcular_tramos, que ademas calcula t_v y a_t y arma un
                DataFrame; muestra cuanto se paga por el trabajo extra y por pandas

Cada version se ejecuta una vez de calentamiento (que tambien sirve pa comparar resultados)
y despues 'repeticiones' veces con timeit; se reporta la mediana y el minimo. La mediana es
la medida representativa: no la mueven las pausas ocasionales del sistema operativo.
Los objetos Trayectoria del Lab 1 se arman antes de medir (si el experimento no los trae ya
en exp.trayectorias) y solo viven mientras dura el benchmark; esa construccion no se mide.

Resultado: benchmark_vectorizacion.csv en la carpeta de salida, una fila por experimento.
"""

import timeit
from pathlib import Path

import numpy as np
import pandas as pd

from models.experimento import Experimento
from pipeline.contexto import ContextoPipeline
from pipeline.etapa import EtapaPipeline
from stages.cinematica import AnalisisCinematico, rapidez_por_tramo
from stages.preparacion import PreparacionTrayectorias

NOMBRE_ARCHIVO = "benchmark_vectorizacion.csv"


class BenchmarkVectorizacion(EtapaPipeline[list[Experimento], list[Experimento]]):
    """Mide tiempos y diferencias numericas entre bucle y vectorizado; no cambia los datos."""

    def __init__(self, repeticiones: int = 5, tolerancia: float = 1e-9) -> None:
        if isinstance(repeticiones, bool) or not isinstance(repeticiones, int) or repeticiones < 1:
            raise ValueError(f"repeticiones debe ser un entero >= 1, llegó: {repeticiones!r}")
        self.repeticiones = repeticiones
        self.tolerancia = tolerancia
        self.resultados = pd.DataFrame()

    def ejecutar(
        self,
        experimentos: list[Experimento],
        contexto: ContextoPipeline,
    ) -> list[Experimento]:
        filas = [self._medir(exp, exp.fps_efectivo(contexto.fps)) for exp in experimentos]
        self.resultados = pd.DataFrame(filas)
        for f in filas:
            print(
                f"  {f['experimento']}: {f['n_tramos']} tramos | bucle {f['t_bucle_mediana_s'] * 1e3:.1f} ms, "
                f"vectorizado {f['t_vectorizado_mediana_s'] * 1e3:.2f} ms (x{f['aceleracion']:.1f}), "
                f"etapa completa {f['t_etapa_mediana_s'] * 1e3:.1f} ms | dif. máx {f['diferencia_max_abs']:.1e}"
            )
            if not f["consistente"]:
                print(f"    OJO: {f['experimento']} no coincide con el Lab 1 dentro de {self.tolerancia:g}")
        if contexto.ruta_salida is not None:
            Path(contexto.ruta_salida).mkdir(parents=True, exist_ok=True)
            ruta = Path(contexto.ruta_salida) / NOMBRE_ARCHIVO
            self.resultados.to_csv(ruta, index=False, float_format="%.9g")
            print(f"  {NOMBRE_ARCHIVO} guardado en {ruta}")
        return experimentos

    def _medir(self, exp: Experimento, fps: float) -> dict[str, object]:
        # las trayectorias solo las usa el bucle del Lab 1, asi que ya no se arman en el pipeline
        trayectorias = exp.trayectorias or PreparacionTrayectorias()._reconstruir_trayectorias(exp)

        def bucle():
            return [v for tray in trayectorias for v in tray.velocidades_tramos(fps)]

        def vectorizado():
            return rapidez_por_tramo(exp.datos, fps)

        def etapa():
            return AnalisisCinematico.calcular_tramos(exp.datos, fps)

        # calentamiento y comparacion de resultados (mismo orden: peaton y frame)
        v_bucle = np.asarray(bucle(), dtype=float)
        v_vector = vectorizado()
        etapa()
        if len(v_bucle) != len(v_vector):
            raise ValueError(
                f"{exp.nombre}: el bucle da {len(v_bucle)} tramos y la version vectorizada "
                f"{len(v_vector)}; las trayectorias no corresponden a la tabla de datos."
            )
        diferencia = float(np.max(np.abs(v_bucle - v_vector))) if len(v_bucle) else 0.0

        t_bucle = timeit.repeat(bucle, number=1, repeat=self.repeticiones)
        t_vector = timeit.repeat(vectorizado, number=1, repeat=self.repeticiones)
        t_etapa = timeit.repeat(etapa, number=1, repeat=self.repeticiones)
        mediana_bucle, mediana_vector = float(np.median(t_bucle)), float(np.median(t_vector))
        return {
            "experimento": exp.nombre,
            "n_observaciones": len(exp.datos),
            "n_peatones": len(trayectorias),
            "n_tramos": len(v_vector),
            "repeticiones": self.repeticiones,
            "t_bucle_mediana_s": mediana_bucle,
            "t_bucle_min_s": float(np.min(t_bucle)),
            "t_vectorizado_mediana_s": mediana_vector,
            "t_vectorizado_min_s": float(np.min(t_vector)),
            "t_etapa_mediana_s": float(np.median(t_etapa)),
            "aceleracion": mediana_bucle / mediana_vector if mediana_vector > 0 else float("nan"),
            "diferencia_max_abs": diferencia,
            "consistente": diferencia <= self.tolerancia,
        }