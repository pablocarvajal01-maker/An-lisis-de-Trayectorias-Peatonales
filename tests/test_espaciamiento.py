"""Pruebas de la etapa de espaciamiento local con K vecinos más cercanos (cKDTree)."""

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
from stages.cinematica import AnalisisCinematico
from stages.espaciamiento import (
    ARCHIVO_RESUMEN_ESPACIAMIENTO,
    CARPETA_ESPACIAMIENTO,
    AnalisisEspaciamiento,
)

FPS = 16.0


def _correr_espaciamiento(obs, k_vecinos=10, salida=None, **opciones):
    exp = Experimento("exp_esp", datos=a_tabla(obs))
    ctx = ContextoPipeline(None, salida, FPS, k_vecinos=k_vecinos)
    etapa = AnalisisEspaciamiento(**opciones)
    with contextlib.redirect_stdout(io.StringIO()):
        AnalisisCinematico().ejecutar([exp], ctx)
        etapa.ejecutar([exp], ctx)
    return exp, etapa


class TestAnalisisEspaciamiento(unittest.TestCase):
    def test_calcula_s10_exacto_en_geometria_conocida(self):
        # 1 peaton central en (0, 0) y 10 vecinos en un circulo de radio exacto r = 1.5 m
        # Todos avanzan a 1.0 m/s en y durante 3 frames (0, 1, 2) -> 2 tramos validos por peaton
        angulos = np.linspace(0, 2 * np.pi, 10, endpoint=False)
        posiciones = [(0.0, 0.0)] + [(1.5 * float(np.cos(a)), 1.5 * float(np.sin(a))) for a in angulos]
        obs = []
        for id_p, (x0, y0) in enumerate(posiciones, start=1):
            for f in range(3):
                obs.append(Observacion(id_p, f, x0, y0 + f / FPS, 1.7))

        exp, etapa = _correr_espaciamiento(obs, k_vecinos=10)
        central = exp.espaciamiento[exp.espaciamiento["id_peaton"] == 1]
        self.assertEqual(len(central), 2)  # frames 0 y 1 tienen tramo en cinematica
        np.testing.assert_allclose(central["s_mean"], 1.5, atol=1e-12)
        np.testing.assert_allclose(central["s_min"], 1.5, atol=1e-12)
        np.testing.assert_allclose(central["s_max"], 1.5, atol=1e-12)
        np.testing.assert_allclose(central["v"], 1.0, atol=1e-12)
        self.assertEqual(int(etapa.resumen["n_frames_excluidos_pocos_peatones"].iloc[0]), 0)

    def test_no_usa_condiciones_periodicas_entre_paredes(self):
        # 2 peatones pegados a pared izquierda (x=-2.4) y 2 a pared derecha (x=2.4)
        # Con K=1 vecino, el vecino mas cercano de (-2.4, 0) debe ser (-2.4, 0.5) a 0.5 m,
        # NO el de x=2.4 aunque periodicamente estuvieran a 0.2 m
        coords = [(-2.4, 0.0), (-2.4, 0.5), (2.4, 0.0), (2.4, 0.5)]
        obs = [
            Observacion(p, f, x, y + f / FPS, 1.7)
            for p, (x, y) in enumerate(coords, start=1)
            for f in range(3)
        ]
        exp, _ = _correr_espaciamiento(obs, k_vecinos=1)
        p1 = exp.espaciamiento[exp.espaciamiento["id_peaton"] == 1]
        np.testing.assert_allclose(p1["s_mean"], 0.5, atol=1e-12)

    def test_mitiga_efecto_borde_usando_vecinos_externos_sin_incluirlos_como_objetivo(self):
        # Peaton 1 dentro del corredor en y=3.8; peatones 2 y 3 fuera (y=4.5, y=5.0)
        # Con K=2: peaton 1 debe encontrar a 2 (0.7 m) y 3 (1.2 m) -> s_mean = 0.95 m,
        # pero peatones 2 y 3 (fuera de y in [-4, 4]) no deben aparecer como objetivo
        coords = [(0.0, 3.8), (0.0, 4.5), (0.0, 5.0)]
        obs = [
            Observacion(p, f, x, y + 0.01 * f, 1.7)
            for p, (x, y) in enumerate(coords, start=1)
            for f in range(3)
        ]
        exp, etapa = _correr_espaciamiento(obs, k_vecinos=2, solo_en_corredor=True)
        self.assertEqual(set(exp.espaciamiento["id_peaton"]), {1})
        np.testing.assert_allclose(exp.espaciamiento["s_mean"], (0.7 + 1.2) / 2.0, atol=1e-12)
        self.assertGreater(int(etapa.resumen["n_obs_fuera_zona_objetivo"].iloc[0]), 0)

    def test_excluye_frames_con_menos_de_k_mas_1_peatones(self):
        # Solo 3 peatones pero K=10 -> todos los frames excluidos sin fallar
        obs = [Observacion(p, f, 0.1 * p, f / FPS, 1.7) for p in (1, 2, 3) for f in range(4)]
        exp, etapa = _correr_espaciamiento(obs, k_vecinos=10)
        self.assertTrue(exp.espaciamiento.empty)
        self.assertEqual(int(etapa.resumen["n_frames_excluidos_pocos_peatones"].iloc[0]), 4)
        self.assertEqual(int(etapa.resumen["n_observaciones_validas"].iloc[0]), 0)

    def test_exporta_resumen_y_detalle_csv(self):
        coords = [(0.0, 0.0), (0.5, 0.0), (0.0, 0.5), (0.5, 0.5)]
        obs = [
            Observacion(p, f, x, y + f / FPS, 1.7)
            for p, (x, y) in enumerate(coords, start=1)
            for f in range(4)
        ]
        with tempfile.TemporaryDirectory() as tmp:
            salida = Path(tmp)
            _correr_espaciamiento(obs, k_vecinos=2, salida=salida)
            resumen = pd.read_csv(salida / ARCHIVO_RESUMEN_ESPACIAMIENTO)
            detalle = pd.read_csv(salida / CARPETA_ESPACIAMIENTO / "exp_esp.csv")
        self.assertEqual(len(resumen), 1)
        self.assertEqual(len(detalle), 12)  # 4 peatones x 3 tramos

    def test_exige_cinematica_previa(self):
        exp = Experimento("sin_cin", datos=a_tabla([]))
        with self.assertRaises(ValueError):
            AnalisisEspaciamiento().ejecutar([exp], ContextoPipeline(None, None, FPS))


if __name__ == "__main__":
    unittest.main()
