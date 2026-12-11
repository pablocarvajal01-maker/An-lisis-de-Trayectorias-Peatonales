"""Pruebas de la etapa de analisis cinematico vectorizado"""

import contextlib
import io
import math
import unittest

import numpy as np

from models.experimento import Experimento
from models.observacion import Observacion, a_tabla
from models.trayectoria import Trayectoria
from pipeline.contexto import ContextoPipeline
from stages.cinematica import AnalisisCinematico

FPS = 16.0


def analizar(observaciones, fps=None, ventana=16, **opciones):
    exp = Experimento("prueba", datos=a_tabla(observaciones), fps=fps)
    contexto = ContextoPipeline(None, None, FPS, ventana_suavizado=ventana)
    with contextlib.redirect_stdout(io.StringIO()):
        AnalisisCinematico(**opciones).ejecutar([exp], contexto)
    return exp


def recto(id_peaton, n, paso=0.0625, frame0=0):
    """avanza 'paso' m por frame sobre y; con el paso por defecto va a 1 m/s a 16 fps"""
    return [Observacion(id_peaton, frame0 + f, 0.0, f * paso, 1.7) for f in range(n)]


class TestTramos(unittest.TestCase):
    def test_rapidez_constante_y_aceleracion_cero(self):
        tramos = analizar(recto(1, 10)).cinematica
        self.assertEqual(len(tramos), 9)
        np.testing.assert_allclose(tramos["v"], 1.0)
        np.testing.assert_allclose(tramos["dt"], 1 / FPS)
        np.testing.assert_allclose(tramos["a_t"].iloc[:-1], 0.0, atol=1e-9)
        self.assertTrue(math.isnan(tramos["a_t"].iloc[-1]))

    def test_no_hay_tramos_entre_peatones_distintos(self):
        exp = analizar(recto(1, 5) + recto(2, 4))
        self.assertEqual(len(exp.cinematica), (5 - 1) + (4 - 1))
        self.assertEqual(exp.cinematica["id_peaton"].tolist(), [1] * 4 + [2] * 3)
        # el ultimo tramo de cada peaton no tiene a_t
        ultimo_de_1 = exp.cinematica[exp.cinematica["id_peaton"] == 1]["a_t"].iloc[-1]
        self.assertTrue(math.isnan(ultimo_de_1))

    def test_hueco_de_frames_usa_el_dt_real_y_el_punto_medio(self):
        # 0.4 m en 4 frames a 16 fps = 0.25 s -> 1.6 m/s, instante en el frame 102
        obs = [Observacion(1, 100, 0.0, 0.0, 1.7), Observacion(1, 104, 0.4, 0.0, 1.7)]
        (tramo,) = analizar(obs).cinematica.itertuples()
        self.assertAlmostEqual(tramo.dt, 0.25)
        self.assertAlmostEqual(tramo.v, 1.6)
        self.assertAlmostEqual(tramo.t_v, 102 / FPS)

    def test_aceleracion_con_intervalos_desiguales(self):
        # tramo 1: frames 0->1, 0.0625 m -> 1 m/s, t_v = 0.5/16
        # tramo 2: frames 1->3, 0.25 m -> 2 m/s, t_v = 2/16
        obs = [Observacion(1, 0, 0.0, 0.0, 1.7), Observacion(1, 1, 0.0, 0.0625, 1.7),
               Observacion(1, 3, 0.0, 0.3125, 1.7)]
        tramos = analizar(obs).cinematica
        np.testing.assert_allclose(tramos["v"], [1.0, 2.0])
        esperado = (2.0 - 1.0) / (2 / FPS - 0.5 / FPS)
        self.assertAlmostEqual(tramos["a_t"].iloc[0], esperado)

    def test_usa_el_fps_del_experimento(self):
        # 0.04 m por frame son 1 m/s a 25 fps
        obs = [Observacion(1, f, 0.0, f * 0.04, 1.7) for f in range(5)]
        np.testing.assert_allclose(analizar(obs, fps=25.0).cinematica["v"], 1.0)

    def test_frames_repetidos_avisan(self):
        obs = [Observacion(1, 0, 0.0, 0.0, 1.7), Observacion(1, 0, 0.1, 0.0, 1.7)]
        with self.assertRaises(ValueError):
            AnalisisCinematico.calcular_tramos(a_tabla(obs), FPS)

    def test_tabla_vacia_no_se_cae(self):
        exp = analizar([])
        self.assertTrue(exp.cinematica.empty)
        self.assertTrue(exp.cinematica_peaton.empty)
        self.assertIn("v_suav_k16", exp.cinematica.columns)


class TestSuavizado(unittest.TestCase):
    def test_media_movil_hacia_atras(self):
        # rapideces 1, 2, 3, 4 m/s (pasos de 1/16, 2/16, 3/16, 4/16 m)
        y = np.cumsum([0, 1, 2, 3, 4]) / FPS
        obs = [Observacion(1, f, 0.0, float(y[f]), 1.7) for f in range(5)]
        tramos = analizar(obs, ventana=2, ventanas_extra=()).cinematica
        np.testing.assert_allclose(tramos["v"], [1, 2, 3, 4])
        self.assertTrue(math.isnan(tramos["v_suav_k2"].iloc[0]))
        np.testing.assert_allclose(tramos["v_suav_k2"].iloc[1:], [1.5, 2.5, 3.5])

    def test_la_ventana_no_mezcla_peatones(self):
        lento = [Observacion(1, f, 0.0, f * 0.0625, 1.7) for f in range(4)]  # 1 m/s
        rapido = [Observacion(2, f, 0.0, f * 0.125, 1.7) for f in range(4)]  # 2 m/s
        tramos = analizar(lento + rapido, ventana=3, ventanas_extra=()).cinematica
        del_2 = tramos[tramos["id_peaton"] == 2]["v_suav_k3"].to_numpy()
        # los 2 primeros tramos del peaton 2 no completan ventana: no toman nada del peaton 1
        self.assertTrue(np.isnan(del_2[:2]).all())
        self.assertAlmostEqual(del_2[2], 2.0)

    def test_calcula_la_ventana_del_contexto_y_las_extra(self):
        tramos = analizar(recto(1, 40), ventana=8, ventanas_extra=(4, 32)).cinematica
        for k in (4, 8, 32):
            self.assertIn(f"v_suav_k{k}", tramos.columns)
            self.assertEqual(int(tramos[f"v_suav_k{k}"].isna().sum()), k - 1)


class TestConsistenciaLab1(unittest.TestCase):
    def test_coincide_con_trayectoria_del_lab_1(self):
        rng = np.random.default_rng(0)
        obs = []
        for p in (1, 2, 3):
            frames = np.sort(rng.choice(np.arange(200), size=60, replace=False))
            xs, ys = rng.normal(0, 0.02, 60).cumsum(), rng.uniform(0.02, 0.09, 60).cumsum()
            obs += [Observacion(p, int(f), float(x), float(y), 1.7) for f, x, y in zip(frames, xs, ys)]
        exp = analizar(obs)
        for p in (1, 2, 3):
            tray = Trayectoria(p, [o for o in obs if o.id_peaton == p])
            tramos = exp.cinematica[exp.cinematica["id_peaton"] == p]
            np.testing.assert_allclose(tramos["v"], tray.velocidades_tramos(FPS))
            np.testing.assert_allclose(tramos["d"], tray.distancias_tramos())
            fila = exp.cinematica_peaton.set_index("id_peaton").loc[p]
            self.assertAlmostEqual(fila["distancia_total"], tray.calcular_distancia_total())
            self.assertAlmostEqual(fila["tiempo_total"], tray.calcular_tiempo_total(FPS))
            self.assertAlmostEqual(fila["velocidad_media"], tray.calcular_velocidad_media(FPS))
            self.assertAlmostEqual(fila["velocidad_maxima"], tray.calcular_velocidad_maxima(FPS))


if __name__ == "__main__":
    unittest.main()