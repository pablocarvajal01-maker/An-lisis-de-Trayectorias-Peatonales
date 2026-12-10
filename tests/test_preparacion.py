"""Pruebas de la reconstruccion de trayectorias desde el DataFrame"""

import contextlib
import io
import unittest

from models.experimento import Experimento
from models.observacion import Observacion, a_tabla
from pipeline.contexto import ContextoPipeline
from stages.preparacion import PreparacionTrayectorias


def preparar(observaciones):
    exp = Experimento("prueba", datos=a_tabla(observaciones))
    with contextlib.redirect_stdout(io.StringIO()):
        PreparacionTrayectorias().ejecutar([exp], ContextoPipeline(None, None))
    return exp.trayectorias


class TestPreparacion(unittest.TestCase):
    def test_una_trayectoria_por_peaton_ordenada(self):
        obs = [Observacion(i, f, 0.0, f * 0.1, 1.7) for i in (3, 1) for f in (2, 0, 1)]
        trayectorias = preparar(obs)
        self.assertEqual([t.id_peaton for t in trayectorias], [1, 3])
        self.assertEqual([o.frame for o in trayectorias[0].observaciones], [0, 1, 2])

    def test_las_observaciones_quedan_con_tipos_de_python(self):
        (tray,) = preparar([Observacion(1, 0, 0.5, 1.0, 1.7), Observacion(1, 1, 0.6, 1.1, 1.7)])
        o = tray.observaciones[0]
        self.assertIsInstance(o.frame, int)
        self.assertIsInstance(o.x, float)
        self.assertAlmostEqual(tray.calcular_distancia_total(), 0.1414213, places=6)

    def test_salta_peatones_de_una_sola_observacion(self):
        obs = [Observacion(1, 0, 0.0, 0.0, 1.7), Observacion(2, 0, 0.0, 0.0, 1.7), Observacion(2, 1, 0.0, 0.1, 1.7)]
        self.assertEqual([t.id_peaton for t in preparar(obs)], [2])

    def test_sin_datos_no_hay_trayectorias(self):
        self.assertEqual(preparar([]), [])


if __name__ == "__main__":
    unittest.main()