"""Pruebas del analisis individual sobre las tablas de la cinematica"""

import contextlib
import io
import unittest

import numpy as np

from models.experimento import Experimento
from models.observacion import Observacion, a_tabla
from models.trayectoria import Trayectoria
from pipeline.contexto import ContextoPipeline
from stages.cinematica import AnalisisCinematico
from stages.individual import COLUMNAS_INDIVIDUALES, AnalisisIndividual

FPS = 16.0


def observaciones(pasos, id_peaton=1, frame0=0):
    """un peaton sobre el eje y; cada paso son los m que avanza en un frame"""
    y, obs = 0.0, [Observacion(id_peaton, frame0, 0.0, 0.0, 1.7)]
    for i, paso in enumerate(pasos, start=1):
        y += paso
        obs.append(Observacion(id_peaton, frame0 + i, 0.0, y, 1.7))
    return obs


def procesar(obs, fps=None, **kwargs):
    """corre cinematica + individual sobre una lista de observaciones"""
    exp = Experimento("a", datos=a_tabla(obs), fps=fps)
    contexto = ContextoPipeline(None, None, FPS)
    with contextlib.redirect_stdout(io.StringIO()):
        AnalisisCinematico().ejecutar([exp], contexto)
        AnalisisIndividual(**kwargs).ejecutar([exp], contexto)
    return exp


def analizar(obs, **kwargs):
    return procesar(obs, **kwargs).resultados_individuales[1]


class TestDetenciones(unittest.TestCase):
    def test_sin_detenciones_si_camina_siempre(self):
        r = analizar(observaciones([0.06] * 40))
        self.assertEqual(r["n_detenciones"], 0)
        self.assertEqual(r["tiempo_detenido"], 0.0)
        self.assertEqual(r["pct_tiempo_detenido"], 0.0)

    def test_una_detencion_larga_se_cuenta(self):
        # 16 frames caminando, 16 quieto, 16 caminando
        r = analizar(observaciones([0.06] * 16 + [0.0] * 16 + [0.06] * 16))
        self.assertEqual(r["n_detenciones"], 1)
        self.assertAlmostEqual(r["tiempo_detenido"], 1.0, places=6)
        self.assertAlmostEqual(r["pct_tiempo_detenido"], 100.0 / 3, places=6)

    def test_la_detencion_va_del_primer_al_ultimo_frame_quieto(self):
        exp = procesar(observaciones([0.06] * 16 + [0.0] * 16 + [0.06] * 16))
        det = exp.detenciones.iloc[0]
        self.assertEqual((det["frame_ini"], det["frame_fin"]), (16, 32))

    def test_una_pausa_corta_no_cuenta(self):
        r = analizar(observaciones([0.06] * 20 + [0.0] * 3 + [0.06] * 20))
        self.assertEqual(r["n_detenciones"], 0)
        self.assertEqual(r["tiempo_detenido"], 0.0)

    def test_dos_detenciones_separadas(self):
        pasos = [0.0] * 10 + [0.06] * 10 + [0.0] * 10 + [0.06] * 10
        r = analizar(observaciones(pasos))
        self.assertEqual(r["n_detenciones"], 2)

    def test_detencion_hasta_el_final_de_la_trayectoria(self):
        exp = procesar(observaciones([0.06] * 10 + [0.0] * 12))
        det = exp.detenciones.iloc[0]
        self.assertEqual((det["frame_ini"], det["frame_fin"]), (10, 22))

    def test_la_duracion_minima_se_puede_cambiar(self):
        obs = observaciones([0.06] * 20 + [0.0] * 3 + [0.06] * 20)
        self.assertEqual(analizar(obs, duracion_minima=0.1)["n_detenciones"], 1)

    def test_los_frames_que_faltan_no_inflan_la_velocidad(self):
        obs = [Observacion(1, 0, 0.0, 0.0, 1.7), Observacion(1, 3, 0.0, 0.01, 1.7), Observacion(1, 20, 0.0, 0.02, 1.7)]
        r = analizar(obs)
        self.assertEqual(r["n_detenciones"], 1)

    def test_las_rachas_no_se_juntan_entre_peatones(self):
        # el peaton 1 termina quieto y el 2 empieza quieto: son dos detenciones distintas
        a = observaciones([0.06] * 10 + [0.0] * 10, id_peaton=1)
        b = observaciones([0.0] * 10 + [0.06] * 10, id_peaton=2)
        exp = procesar(a + b)
        self.assertEqual(exp.detenciones["id_peaton"].tolist(), [1, 2])
        self.assertEqual(exp.resultados_individuales[1]["n_detenciones"], 1)
        self.assertEqual(exp.resultados_individuales[2]["n_detenciones"], 1)


class TestIndicadores(unittest.TestCase):
    def test_coincide_con_los_metodos_de_trayectoria(self):
        rng = np.random.default_rng(3)
        obs, trayectorias = [], {}
        for id_peaton in range(1, 6):
            pasos = rng.uniform(0.0, 0.1, 60)
            pasos[20:35] = 0.0  # una pausa pa que haya detenciones
            o = observaciones(pasos, id_peaton=id_peaton, frame0=10 * id_peaton)
            obs += o
            trayectorias[id_peaton] = Trayectoria(id_peaton, o)

        exp = procesar(obs)
        for id_peaton, tray in trayectorias.items():
            r = exp.resultados_individuales[id_peaton]
            self.assertAlmostEqual(r["tiempo_total"], tray.calcular_tiempo_total(FPS), places=9)
            self.assertAlmostEqual(r["distancia_total"], tray.calcular_distancia_total(), places=9)
            self.assertAlmostEqual(r["desplazamiento"], tray.calcular_desplazamiento(), places=9)
            self.assertAlmostEqual(r["velocidad_media"], tray.calcular_velocidad_media(FPS), places=9)
            self.assertAlmostEqual(r["velocidad_maxima"], tray.calcular_velocidad_maxima(FPS), places=9)
            self.assertAlmostEqual(r["eficiencia"], tray.calcular_eficiencia(), places=9)
            self.assertEqual(r["n_detenciones"], 1)

    def test_peaton_quieto_tiene_eficiencia_cero(self):
        r = analizar(observaciones([0.0] * 20))
        self.assertEqual(r["eficiencia"], 0.0)
        self.assertEqual(r["velocidad_media"], 0.0)
        self.assertAlmostEqual(r["pct_tiempo_detenido"], 100.0, places=6)

    def test_la_tabla_tiene_una_fila_por_peaton_y_las_columnas_del_csv(self):
        exp = procesar(observaciones([0.06] * 10, id_peaton=1) + observaciones([0.05] * 10, id_peaton=2))
        self.assertEqual(exp.individual.index.tolist(), [1, 2])
        self.assertEqual(list(exp.individual.columns), COLUMNAS_INDIVIDUALES)

    def test_sin_cinematica_avisa_que_falta_la_etapa(self):
        exp = Experimento("a", datos=a_tabla(observaciones([0.06] * 10)))
        with self.assertRaises(ValueError):
            AnalisisIndividual().ejecutar([exp], ContextoPipeline(None, None, FPS))


if __name__ == "__main__":
    unittest.main()