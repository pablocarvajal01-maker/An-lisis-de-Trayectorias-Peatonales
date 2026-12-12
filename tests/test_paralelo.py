"""Pruebas del reparto en procesos y de la carga en paralelo"""

import contextlib
import io
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import pandas as pd

from pipeline import paralelo
from pipeline.contexto import ContextoPipeline
from pipeline.paralelo import guardar_csvs, mapear
from stages.carga import CargaExperimentos


def cuadrado(x):
    return x * x


def falla(x):
    raise ValueError(f"malo {x}")


def escribir(carpeta, nombre, n_peatones):
    lineas = ["# <number> <frame> <x> [in m] <y> [in m] <z> [in m] <rot> [in rad] <id> <flag>"]
    for p in range(1, n_peatones + 1):
        lineas += [f"{p} {f} {0.1 * p:.2f} {0.05 * f:.2f} 1.7 0.0 -1 1" for f in range(20)]
    (carpeta / nombre).write_text("\n".join(lineas) + "\n", encoding="utf-8")


class TestMapear(unittest.TestCase):
    def test_mantiene_el_orden_en_serie_y_en_procesos(self):
        argumentos = [(i,) for i in range(6)]
        esperado = [i * i for i in range(6)]
        self.assertEqual(mapear(cuadrado, argumentos, procesos=1), esperado)
        self.assertEqual(mapear(cuadrado, argumentos, procesos=2), esperado)

    def test_lista_vacia(self):
        self.assertEqual(mapear(cuadrado, [], procesos=2), [])

    def test_las_excepciones_conservan_su_tipo(self):
        with self.assertRaises(ValueError):
            mapear(falla, [(1,), (2,)], procesos=2)

    def test_el_tope_de_procesos_se_respeta(self):
        argumentos = [(i,) for i in range(20)]

        class PoolFalso:
            usados = None

            def __init__(self, max_workers):
                PoolFalso.usados = max_workers

            def __enter__(self):
                return self

            def __exit__(self, *exc):
                return False

            def submit(self, funcion, *a):
                return mock.Mock(result=lambda: funcion(*a))

        with mock.patch.object(paralelo, "ProcessPoolExecutor", PoolFalso):
            with mock.patch.object(paralelo.os, "cpu_count", return_value=32):
                mapear(cuadrado, argumentos)  # procesos=None
                self.assertEqual(PoolFalso.usados, paralelo.MAX_PROCESOS)
            mapear(cuadrado, argumentos, procesos=16)  # pedido explícito
            self.assertEqual(PoolFalso.usados, paralelo.MAX_PROCESOS)


class TestGuardarCsvs(unittest.TestCase):
    def test_el_archivo_es_igual_al_de_to_csv(self):
        tabla = pd.DataFrame({"a": range(7), "b": [i / 7 for i in range(7)]})
        opciones = {"index": False, "float_format": "%.6f"}
        with tempfile.TemporaryDirectory() as tmp:
            carpeta = Path(tmp)
            tabla.to_csv(carpeta / "esperado.csv", **opciones)
            for procesos, minimo in ((1, 0), (2, 0), (2, 10**9)):
                guardar_csvs(
                    [(tabla, carpeta / f"x{i}.csv", opciones) for i in range(3)],
                    procesos=procesos, filas_minimas=minimo,
                )
                esperado = (carpeta / "esperado.csv").read_bytes()
                for i in range(3):
                    self.assertEqual((carpeta / f"x{i}.csv").read_bytes(), esperado)


class TestCargaParalela(unittest.TestCase):
    def test_en_paralelo_da_lo_mismo_que_en_serie(self):
        with tempfile.TemporaryDirectory() as tmp:
            carpeta = Path(tmp)
            for i, n in enumerate((3, 5, 4), start=1):
                escribir(carpeta, f"uni_corr_500_0{i}.txt", n)
            contexto = ContextoPipeline(carpeta, carpeta)
            with contextlib.redirect_stdout(io.StringIO()):
                serie = CargaExperimentos(procesos=1).ejecutar(None, contexto)
                en_paralelo = CargaExperimentos(procesos=2, bytes_minimos_paralelo=0).ejecutar(None, contexto)
        self.assertEqual([e.nombre for e in serie], [e.nombre for e in en_paralelo])
        for a, b in zip(serie, en_paralelo):
            self.assertTrue(a.datos.equals(b.datos))
            self.assertEqual(a.limpieza, b.limpieza)


if __name__ == "__main__":
    unittest.main()