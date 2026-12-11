"""Pruebas de la etapa de estadística descriptiva e identificación de atípicos por IQR."""

import contextlib
import io
import math
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from models.experimento import Experimento
from models.observacion import Observacion, a_tabla
from pipeline.contexto import ContextoPipeline
from stages.cinematica import AnalisisCinematico
from stages.estadistica import (
    ARCHIVO_ATIPICOS,
    ARCHIVO_ESTADISTICA,
    AnalisisEstadistico,
)

FPS = 16.0


def experimento_desde_velocidades(nombre: str, velocidades_por_peaton: dict[int, list[float]]) -> Experimento:
    """Construye un experimento donde cada peatón tiene tramos con las rapideces exactas indicadas."""
    obs = []
    for id_p, velocidades in velocidades_por_peaton.items():
        y = 0.0
        obs.append(Observacion(id_p, 0, 0.0, y, 1.7))
        for frame, v in enumerate(velocidades, start=1):
            y += v / FPS
            obs.append(Observacion(id_p, frame, 0.0, y, 1.7))
    exp = Experimento(nombre, datos=a_tabla(obs))
    with contextlib.redirect_stdout(io.StringIO()):
        AnalisisCinematico().ejecutar([exp], ContextoPipeline(None, None, FPS))
    return exp


def ejecutar_estadistica(experimentos, salida=None, **opciones):
    etapa = AnalisisEstadistico(**opciones)
    with contextlib.redirect_stdout(io.StringIO()):
        devueltos = etapa.ejecutar(experimentos, ContextoPipeline(None, salida, FPS))
    return etapa, devueltos


class TestAnalisisEstadistico(unittest.TestCase):
    def test_calcula_todos_los_indicadores_descriptivos_exactos(self):
        # 10 rapideces conocidas: 1.0, 2.0, ..., 10.0 m/s en un mismo peaton
        velocidades = [float(i) for i in range(1, 11)]
        exp = experimento_desde_velocidades("exp_a", {1: velocidades})
        etapa, _ = ejecutar_estadistica([exp])

        fila = etapa.resultados_estadistica[
            (etapa.resultados_estadistica["experimento"] == "exp_a")
            & (etapa.resultados_estadistica["unidad_analisis"] == "instantanea")
        ].iloc[0]

        arr = np.array(velocidades)
        self.assertEqual(int(fila["n"]), 10)
        self.assertAlmostEqual(fila["media"], float(np.mean(arr)), places=6)
        self.assertAlmostEqual(fila["mediana"], float(np.median(arr)), places=6)
        self.assertAlmostEqual(fila["min"], 1.0, places=6)
        self.assertAlmostEqual(fila["max"], 10.0, places=6)
        self.assertAlmostEqual(fila["varianza"], float(np.var(arr, ddof=1)), places=6)
        self.assertAlmostEqual(fila["desviacion_estandar"], float(np.std(arr, ddof=1)), places=6)
        p10, q1, q3, p90 = np.percentile(arr, [10, 25, 75, 90])
        self.assertAlmostEqual(fila["q1"], float(q1), places=6)
        self.assertAlmostEqual(fila["q3"], float(q3), places=6)
        self.assertAlmostEqual(fila["iqr"], float(q3 - q1), places=6)
        self.assertAlmostEqual(fila["p10"], float(p10), places=6)
        self.assertAlmostEqual(fila["p90"], float(p90), places=6)

    def test_distingue_unidad_instantanea_y_por_peaton(self):
        # Peaton 1 (lento, 10 tramos a 0.5 m/s) vs Peaton 2 (rapido, 2 tramos a 1.5 m/s)
        # Media instantanea = (10*0.5 + 2*1.5) / 12 = 8/12 = 0.6667
        # Media por peaton  = (0.5 + 1.5) / 2 = 1.0
        exp = experimento_desde_velocidades("exp_u", {1: [0.5] * 10, 2: [1.5] * 2})
        etapa, _ = ejecutar_estadistica([exp])

        tabla = etapa.resultados_estadistica.set_index("unidad_analisis")
        self.assertAlmostEqual(tabla.loc["instantanea", "media"], 8.0 / 12.0, places=6)
        self.assertAlmostEqual(tabla.loc["por_peaton", "media"], 1.0, places=6)
        self.assertEqual(int(tabla.loc["instantanea", "n"]), 12)
        self.assertEqual(int(tabla.loc["por_peaton", "n"]), 2)

    def test_identifica_atipicos_iqr_sin_eliminar_observaciones(self):
        # 20 tramos normales entre 0.9 y 1.1 m/s + 1 detenido (0.02) + 1 pico alto (3.5)
        normales = [0.9 + 0.01 * i for i in range(20)]
        exp = experimento_desde_velocidades("exp_atip", {1: normales + [0.02, 3.5]})
        n_antes = len(exp.cinematica)

        etapa, _ = ejecutar_estadistica([exp])

        # No se elimina ninguna fila
        self.assertEqual(len(exp.cinematica), n_antes)
        self.assertEqual(int(exp.cinematica["atipico_iqr_bajo"].sum()), 1)
        self.assertEqual(int(exp.cinematica["atipico_iqr_alto"].sum()), 1)
        self.assertEqual(int(exp.cinematica["es_atipico_iqr"].sum()), 2)

        diag = etapa.resultados_atipicos[
            etapa.resultados_atipicos["unidad_analisis"] == "instantanea"
        ].iloc[0]
        self.assertEqual(int(diag["n_atipicos_bajos"]), 1)
        self.assertEqual(int(diag["n_atipicos_altos"]), 1)
        self.assertEqual(int(diag["n_atipicos_total"]), 2)
        self.assertEqual(int(diag["n_atipicos_detenidos"]), 1)
        self.assertEqual(int(diag["n_atipicos_velocidad_alta"]), 1)
        self.assertEqual(int(diag["n_peatones_con_atipicos"]), 1)
        self.assertAlmostEqual(diag["v_atipicos_min"], 0.02, places=6)
        self.assertAlmostEqual(diag["v_atipicos_max"], 3.5, places=6)

    def test_detecta_atipicos_en_tramos_con_hueco_temporal(self):
        # 10 tramos normales a 1.0 m/s y un tramo con hueco de 3 frames a 4.0 m/s
        obs = [Observacion(1, f, 0.0, f / FPS, 1.7) for f in range(11)]
        # salto de frame 10 -> 13 (dt = 3/16 s), dy = 4.0 * 3/16 = 0.75 m -> v = 4.0 m/s
        obs.append(Observacion(1, 13, 0.0, 10 / FPS + 0.75, 1.7))
        exp = Experimento("exp_hueco", datos=a_tabla(obs))
        with contextlib.redirect_stdout(io.StringIO()):
            AnalisisCinematico().ejecutar([exp], ContextoPipeline(None, None, FPS))

        etapa, _ = ejecutar_estadistica([exp])
        diag = etapa.resultados_atipicos[
            etapa.resultados_atipicos["unidad_analisis"] == "instantanea"
        ].iloc[0]
        self.assertEqual(int(diag["n_atipicos_altos"]), 1)
        self.assertEqual(int(diag["n_atipicos_con_hueco"]), 1)

    def test_exporta_csvs_a_ruta_salida(self):
        exp1 = experimento_desde_velocidades("exp_1", {1: [1.0] * 5, 2: [1.2] * 5})
        exp2 = experimento_desde_velocidades("exp_2", {1: [0.6] * 5, 2: [0.8] * 5})
        with tempfile.TemporaryDirectory() as tmp:
            salida = Path(tmp)
            ejecutar_estadistica([exp1, exp2], salida=salida)
            est = pd.read_csv(salida / ARCHIVO_ESTADISTICA)
            atip = pd.read_csv(salida / ARCHIVO_ATIPICOS)

        self.assertEqual(len(est), 4)  # 2 experimentos x 2 unidades de analisis
        self.assertEqual(len(atip), 4)
        self.assertEqual(set(est["unidad_analisis"]), {"instantanea", "por_peaton"})

    def test_experimento_vacio_no_se_cae(self):
        exp = Experimento("vacio", datos=a_tabla([]))
        with contextlib.redirect_stdout(io.StringIO()):
            AnalisisCinematico().ejecutar([exp], ContextoPipeline(None, None, FPS))

        etapa, _ = ejecutar_estadistica([exp])
        self.assertEqual(len(etapa.resultados_estadistica), 2)
        self.assertTrue((etapa.resultados_estadistica["n"] == 0).all())
        self.assertTrue(math.isnan(etapa.resultados_estadistica["media"].iloc[0]))
        self.assertIn("es_atipico_iqr", exp.cinematica.columns)

    def test_exige_ejecutar_cinematica_previamente(self):
        exp = Experimento("sin_cine", datos=a_tabla([]))
        with self.assertRaises(ValueError):
            ejecutar_estadistica([exp])

    def test_rechaza_parametros_invalidos(self):
        for kwargs in (
            {"factor_iqr": 0},
            {"factor_iqr": -1.5},
            {"umbral_detencion": 0.0},
            {"umbral_velocidad_alta": float("nan")},
        ):
            with self.assertRaises(ValueError):
                AnalisisEstadistico(**kwargs)


if __name__ == "__main__":
    unittest.main()
