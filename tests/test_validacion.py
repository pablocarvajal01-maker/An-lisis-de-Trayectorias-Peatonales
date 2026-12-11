"""Pruebas de la validacion, puntos fuera de rango y saltos imposibles"""

import contextlib
import io
import unittest

from models.experimento import Experimento
from models.observacion import Observacion, a_tabla
from pipeline.contexto import ContextoPipeline
from stages.validacion import ValidacionExperimentos

CONTEXTO = ContextoPipeline(None, None, 16.0)


def validar_experimento(observaciones, fps=None, **opciones):
    exp = Experimento("prueba", datos=a_tabla(observaciones), fps=fps)
    with contextlib.redirect_stdout(io.StringIO()):
        (resultado,) = ValidacionExperimentos(**opciones).ejecutar([exp], CONTEXTO)
    return resultado


def validar(observaciones, **opciones):
    return validar_experimento(observaciones, **opciones).datos


def camina(id_peaton, n=10, y0=0.0, paso=0.0625):
    """peaton que avanza paso m por frame, con el paso por defecto va a 1 m/s a 16 fps"""
    return [Observacion(id_peaton, f, 0.0, y0 + f * paso, 1.7) for f in range(n)]


class TestValidacion(unittest.TestCase):
    def test_deja_pasar_datos_normales(self):
        self.assertEqual(len(validar(camina(1))), 10)

    def test_elimina_puntos_fuera_de_rango(self):
        obs = camina(1) + [Observacion(1, 20, 0.0, -1260.0, 1.7), Observacion(1, 21, 0.0, 428.0, 1.7)]
        resultado = validar(obs)
        self.assertEqual(len(resultado), 10)
        self.assertTrue((resultado["y"].abs() < 15).all())

    def test_elimina_x_fuera_del_corredor(self):
        obs = camina(1) + [Observacion(1, 20, 9.0, 1.0, 1.7)]
        self.assertEqual(len(validar(obs)), 10)

    def test_elimina_salto_imposible_pero_conserva_los_vecinos(self):
        obs = camina(1)
        obs[5] = Observacion(1, 5, 3.0, obs[5].y, 1.7)
        resultado = validar(obs)
        self.assertEqual(resultado["frame"].tolist(), [0, 1, 2, 3, 4, 6, 7, 8, 9])

    def test_salto_de_un_peaton_no_afecta_a_otro(self):
        malo = camina(1)
        malo[5] = Observacion(1, 5, 3.0, malo[5].y, 1.7)
        resultado = validar(malo + camina(2))
        self.assertEqual((resultado["id_peaton"] == 2).sum(), 10)
        self.assertEqual((resultado["id_peaton"] == 1).sum(), 9)

    def test_hueco_de_frames_no_cuenta_como_salto(self):
        # 1 m en 16 frames es 1 m/s aunque falten frames en el medio
        obs = [Observacion(1, 0, 0.0, 0.0, 1.7), Observacion(1, 16, 0.0, 1.0, 1.7)]
        self.assertEqual(len(validar(obs)), 2)

    def test_descarta_trayectorias_demasiado_cortas(self):
        obs = camina(1) + camina(2, n=1)
        self.assertEqual(set(validar(obs)["id_peaton"]), {1})

    def test_frames_repetidos_se_quedan_con_el_primero(self):
        obs = camina(1, n=3) + [Observacion(1, 2, 0.0, 0.5, 1.7)]
        resultado = validar(obs)
        self.assertEqual(resultado["frame"].tolist(), [0, 1, 2])
        self.assertAlmostEqual(resultado["y"].iloc[-1], 2 * 0.0625)

    def test_ordena_por_peaton_y_frame(self):
        obs = list(reversed(camina(2, n=3))) + list(reversed(camina(1, n=3)))
        resultado = validar(obs)
        self.assertEqual(resultado["id_peaton"].tolist(), [1, 1, 1, 2, 2, 2])
        self.assertEqual(resultado["frame"].tolist(), [0, 1, 2, 0, 1, 2])

    def test_los_saltos_usan_el_fps_del_experimento(self):
        obs = [Observacion(1, f, 0.0, f * 0.18, 1.7) for f in range(10)]
        for fps, esperado in ((None, 10), (25.0, 10), (32.0, 1)):
            resultado = validar_experimento(obs, fps=fps, min_observaciones=1).datos
            self.assertEqual(len(resultado), esperado, fps)

    def test_el_rango_por_defecto_deja_los_bordes_del_corredor(self):
        # el corredor mide 5 m de ancho, un peaton pegado a la pared esta a 2.4 m
        obs = [Observacion(1, f, 2.4, f * 0.0625, 1.7) for f in range(10)] + [Observacion(1, 10, 9.0, 0.6, 1.7)]
        self.assertEqual(len(validar(obs)), 10)

    def test_solo_flag_1(self):
        obs = camina(1) + [Observacion(1, 10, 0.0, 0.7, 1.7, flag=12)]
        self.assertEqual(len(validar(obs, solo_flag_1=True)), 10)
        self.assertEqual(len(validar(obs)), 11)

    def test_registra_lo_que_saca_cada_regla(self):
        obs = camina(1, n=5) + [
            Observacion(1, 20, 0.0, -1260.0, 1.7),  # fuera de rango
            Observacion(1, -3, 0.0, 0.0, 1.7),  # frame negativo
            Observacion(1, 4, 0.0, 0.25, 1.7),  # frame repetido
        ] + camina(2, n=1)  # trayectoria corta
        limpieza = validar_experimento(obs).limpieza
        self.assertEqual(limpieza["fuera_de_rango"], 1)
        self.assertEqual(limpieza["frames_invalidos"], 1)
        self.assertEqual(limpieza["frames_duplicados"], 1)
        self.assertEqual(limpieza["saltos_imposibles"], 0)
        self.assertEqual(limpieza["trayectorias_cortas"], 1)
        self.assertEqual(limpieza["valores_no_finitos"], 0)
        self.assertEqual(limpieza["observaciones_iniciales"], 9)
        self.assertEqual(limpieza["observaciones_finales"], 5)
        self.assertEqual(limpieza["peatones_iniciales"], 2)
        self.assertEqual(limpieza["peatones_finales"], 1)

    def test_detecta_huecos_temporales_sin_eliminarlos(self):
        # salto de frame 0 -> 4 (3 faltantes) y 4 -> 7 (2 faltantes) = 2 huecos, 5 frames faltantes
        obs = [
            Observacion(1, 0, 0.0, 0.0, 1.7),
            Observacion(1, 4, 0.0, 0.25, 1.7),
            Observacion(1, 7, 0.0, 0.45, 1.7),
        ]
        exp = validar_experimento(obs)
        self.assertEqual(len(exp.datos), 3)
        self.assertEqual(exp.limpieza["huecos_temporales"], 2)
        self.assertEqual(exp.limpieza["frames_faltantes_total"], 5)

    def test_filtra_valores_no_finitos_en_z(self):
        obs = camina(1, n=4) + [Observacion(1, 4, 0.0, 0.25, float("inf"))]
        exp = validar_experimento(obs)
        self.assertEqual(len(exp.datos), 4)
        self.assertEqual(exp.limpieza["valores_no_finitos"], 1)

    def test_reporta_observaciones_fuera_de_paredes_nominales(self):
        # x = 2.8 está dentro de x_max_abs (3.5) pero fuera de las paredes del corredor ([-2.5, 2.5])
        obs = [Observacion(1, f, 2.8, f * 0.0625, 1.7) for f in range(3)]
        exp = validar_experimento(obs)
        self.assertEqual(len(exp.datos), 3)
        self.assertEqual(exp.limpieza["fuera_paredes_corredor"], 3)

    def test_rechaza_fps_invalido_en_experimento(self):
        with self.assertRaises(ValueError):
            validar_experimento(camina(1, n=3), fps=0.0)
        with self.assertRaises(ValueError):
            validar_experimento(camina(1, n=3), fps=-16.0)

    def test_tabla_vacia_no_se_cae(self):
        exp = validar_experimento([])
        self.assertTrue(exp.datos.empty)
        self.assertEqual(exp.limpieza["observaciones_iniciales"], 0)
        self.assertEqual(exp.limpieza["huecos_temporales"], 0)


if __name__ == "__main__":
    unittest.main()