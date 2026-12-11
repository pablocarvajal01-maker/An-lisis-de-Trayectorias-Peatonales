"""Pruebas de la comparacion bucle contra vectorizado"""

import contextlib
import io
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from models.experimento import Experimento
from models.observacion import Observacion, a_tabla
from pipeline.contexto import ContextoPipeline
from stages.benchmark import NOMBRE_ARCHIVO, BenchmarkVectorizacion
from stages.cinematica import rapidez_por_tramo
from stages.preparacion import PreparacionTrayectorias


def experimento(nombre="exp", peatones=(1, 2, 3), n=20, fps=None):
    rng = np.random.default_rng(1)
    obs = [
        Observacion(p, f, float(rng.normal(0, 0.01)), f * 0.06, 1.7)
        for p in peatones for f in range(n)
    ]
    exp = Experimento(nombre, datos=a_tabla(obs), fps=fps)
    with contextlib.redirect_stdout(io.StringIO()):
        PreparacionTrayectorias().ejecutar([exp], ContextoPipeline(None, None))
    return exp


def correr(experimentos, salida=None, **opciones):
    etapa = BenchmarkVectorizacion(**opciones)
    with contextlib.redirect_stdout(io.StringIO()):
        devuelto = etapa.ejecutar(experimentos, ContextoPipeline(None, salida))
    return etapa, devuelto


class TestRapidezPorTramo(unittest.TestCase):
    def test_coincide_con_el_bucle_del_lab_1(self):
        exp = experimento()
        en_bucle = [v for t in exp.trayectorias for v in t.velocidades_tramos(16.0)]
        np.testing.assert_allclose(rapidez_por_tramo(exp.datos, 16.0), en_bucle)

    def test_no_crea_tramos_entre_peatones(self):
        exp = experimento(peatones=(1, 2), n=5)
        self.assertEqual(len(rapidez_por_tramo(exp.datos, 16.0)), 2 * 4)


class TestBenchmark(unittest.TestCase):
    def test_arma_las_trayectorias_si_el_experimento_no_las_trae(self):
        con = experimento()
        sin = Experimento("sin", datos=con.datos)
        etapa, _ = correr([sin], repeticiones=1)
        self.assertEqual(sin.trayectorias, [])  # no las deja guardadas
        fila = etapa.resultados.iloc[0]
        self.assertEqual(fila["n_peatones"], 3)
        self.assertTrue(fila["consistente"])

    def test_una_fila_por_experimento_y_consistente(self):
        etapa, _ = correr([experimento("a"), experimento("b", n=40)], repeticiones=2)
        r = etapa.resultados
        self.assertEqual(r["experimento"].tolist(), ["a", "b"])
        self.assertEqual(r["n_tramos"].tolist(), [3 * 19, 3 * 39])
        self.assertTrue(r["consistente"].all())
        self.assertTrue((r["diferencia_max_abs"] < 1e-12).all())
        self.assertTrue((r[["t_bucle_mediana_s", "t_vectorizado_mediana_s"]] > 0).all().all())

    def test_guarda_el_csv(self):
        with tempfile.TemporaryDirectory() as tmp:
            correr([experimento()], salida=Path(tmp), repeticiones=1)
            tabla = pd.read_csv(Path(tmp) / NOMBRE_ARCHIVO)
        self.assertEqual(len(tabla), 1)
        for columna in ("n_observaciones", "repeticiones", "t_bucle_mediana_s", "aceleracion"):
            self.assertIn(columna, tabla.columns)

    def test_no_cambia_los_experimentos(self):
        exp = experimento()
        antes = exp.datos.copy()
        _, devuelto = correr([exp], repeticiones=1)
        self.assertIs(devuelto[0], exp)
        pd.testing.assert_frame_equal(exp.datos, antes)

    def test_usa_el_fps_del_experimento(self):
        etapa, _ = correr([experimento(fps=25.0)], repeticiones=1)
        self.assertTrue(etapa.resultados["consistente"].iloc[0])

    def test_trayectorias_que_no_calzan_con_la_tabla_avisan(self):
        exp = experimento()
        exp.trayectorias = exp.trayectorias[:1]
        with self.assertRaises(ValueError):
            correr([exp], repeticiones=1)

    def test_rechaza_repeticiones_invalidas(self):
        for malo in (0, -1, 2.5, True):
            with self.assertRaises(ValueError):
                BenchmarkVectorizacion(repeticiones=malo)


if __name__ == "__main__":
    unittest.main()