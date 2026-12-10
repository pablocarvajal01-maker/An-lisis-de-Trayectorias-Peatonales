"""Pruebas de la forma tabular de las observaciones"""

import unittest

from models.observacion import COLUMNAS_OBSERVACION, Observacion, a_observaciones, a_tabla, tabla_vacia


class TestTablaObservaciones(unittest.TestCase):
    def test_tabla_vacia_tiene_las_columnas(self):
        tabla = tabla_vacia()
        self.assertTrue(tabla.empty)
        self.assertEqual(list(tabla.columns), COLUMNAS_OBSERVACION)

    def test_ida_y_vuelta(self):
        obs = [Observacion(1, 0, 0.5, 1.0, 1.7), Observacion(2, 3, -0.5, 2.0, 1.6, flag=12)]
        tabla = a_tabla(obs)
        self.assertEqual(len(tabla), 2)
        self.assertEqual(str(tabla["frame"].dtype), "int64")
        self.assertEqual(a_observaciones(tabla), obs)

    def test_lista_vacia_da_tabla_vacia(self):
        self.assertTrue(a_tabla([]).empty)


if __name__ == "__main__":
    unittest.main()