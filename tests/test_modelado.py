"""Pruebas de modelado matemático con curve_fit (lineal y Weidmann), incertidumbre y validación."""

import contextlib
import io
import math
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from models.experimento import Experimento
from pipeline.contexto import ContextoPipeline
from stages.modelado import (
    ARCHIVO_METRICAS,
    ARCHIVO_PARAMETROS,
    ARCHIVO_RESIDUOS_RESUMEN,
    CARPETA_MODELADO,
    ModeladoVelocidadEspaciamiento,
    calcular_metricas,
    modelo_weidmann,
)


def _exp_sintetico_weidmann(
    nombre: str,
    s_min: float,
    s_max: float,
    n_frames: int = 80,
    v0: float = 1.4,
    T: float = 0.8,
    ell: float = 0.45,
    ruido: float = 0.02,
    semilla: int = 42,
) -> Experimento:
    rng = np.random.default_rng(semilla)
    frames = np.repeat(np.arange(n_frames), 3)
    ids = np.tile([1, 2, 3], n_frames)
    s = rng.uniform(s_min, s_max, size=len(frames))
    v = np.clip(modelo_weidmann(s, v0, T, ell) + rng.normal(0.0, ruido, size=len(frames)), 0.01, None)
    tabla = pd.DataFrame({
        "id_peaton": ids,
        "frame": frames,
        "tiempo_s": frames / 16.0,
        "x": np.zeros(len(frames)),
        "y": np.zeros(len(frames)),
        "n_peatones_frame": np.full(len(frames), 15),
        "s_mean": s,
        "s_min": s * 0.7,
        "s_max": s * 1.3,
        "v": v,
        "v_suav": v,
        "t_v": (frames + 0.5) / 16.0,
        "dt": np.full(len(frames), 1.0 / 16.0),
    })
    exp = Experimento(nombre)
    exp.espaciamiento = tabla
    return exp


class TestModeladoVelocidadEspaciamiento(unittest.TestCase):
    def test_recupera_parametros_weidmann_y_supera_al_lineal_en_test(self):
        exp = _exp_sintetico_weidmann("exp_w", 0.55, 3.5, n_frames=120, v0=1.4, T=0.8, ell=0.45, ruido=0.015)
        ctx = ContextoPipeline(
            None, None, estrategia_validacion="bloques_temporales", proporcion_entrenamiento=0.8, ventana_suavizado=4
        )
        etapa = ModeladoVelocidadEspaciamiento(ajustar_por_experimento=False)
        with contextlib.redirect_stdout(io.StringIO()):
            etapa.ejecutar([exp], ctx)

        params_w = etapa.parametros[
            (etapa.parametros["alcance"] == "global") & (etapa.parametros["modelo"] == "weidmann")
        ].set_index("parametro")
        self.assertTrue(params_w["convergio"].all())
        self.assertAlmostEqual(params_w.loc["v0", "valor"], 1.4, delta=0.06)
        self.assertAlmostEqual(params_w.loc["T", "valor"], 0.8, delta=0.12)
        self.assertAlmostEqual(params_w.loc["ell", "valor"], 0.45, delta=0.06)
        self.assertTrue(params_w["incertidumbre_valida"].all())
        self.assertTrue((params_w["error_estandar"] > 0).all())
        # verificar formula IC95 = valor +/- 1.96 * SE
        for p in ("v0", "T", "ell"):
            val = params_w.loc[p, "valor"]
            se = params_w.loc[p, "error_estandar"]
            self.assertAlmostEqual(params_w.loc[p, "ic95_inferior"], val - 1.96 * se, places=9)
            self.assertAlmostEqual(params_w.loc[p, "ic95_superior"], val + 1.96 * se, places=9)

        met_te = etapa.metricas[
            (etapa.metricas["alcance"] == "global") & (etapa.metricas["conjunto"] == "test")
        ].set_index("modelo")
        self.assertLess(met_te.loc["weidmann", "rmse"], met_te.loc["lineal", "rmse"])
        self.assertGreater(met_te.loc["weidmann", "r2"], 0.95)

    def test_bloques_temporales_no_mezclan_frames_y_respetan_embargo(self):
        exp = _exp_sintetico_weidmann("exp_t", 0.6, 3.0, n_frames=100)
        ctx = ContextoPipeline(
            None, None, estrategia_validacion="bloques_temporales", proporcion_entrenamiento=0.75, ventana_suavizado=5
        )
        etapa = ModeladoVelocidadEspaciamiento(ajustar_por_experimento=False)
        with contextlib.redirect_stdout(io.StringIO()):
            etapa.ejecutar([exp], ctx)

        pred = exp.predicciones_modelado
        max_train = int(pred[pred["conjunto"] == "train"]["frame"].max())
        min_test = int(pred[pred["conjunto"] == "test"]["frame"].min())
        self.assertGreater(min_test, max_train + 5)

    def test_estrategia_experimentos_independientes_separa_experimentos_completos(self):
        exps = [
            _exp_sintetico_weidmann(f"exp_{i}", 0.55 + 0.4 * i, 1.2 + 0.4 * i, n_frames=40, semilla=i)
            for i in range(5)
        ]
        ctx = ContextoPipeline(
            None, None, estrategia_validacion="experimentos", proporcion_entrenamiento=0.8
        )
        etapa = ModeladoVelocidadEspaciamiento(ajustar_por_experimento=False)
        with contextlib.redirect_stdout(io.StringIO()):
            etapa.ejecutar(exps, ctx)

        self.assertEqual(etapa.estrategia_efectiva, "experimentos")
        self.assertEqual(len(etapa.experimentos_test), 1)
        for exp in exps:
            conjuntos = set(exp.predicciones_modelado["conjunto"])
            self.assertEqual(len(conjuntos), 1)
            if exp.nombre in etapa.experimentos_test:
                self.assertEqual(conjuntos, {"test"})
            else:
                self.assertEqual(conjuntos, {"train"})

    def test_r2_no_se_calcula_sin_variabilidad_suficiente(self):
        v_const = np.full(20, 1.0)
        v_pred = np.full(20, 1.0)
        m = calcular_metricas(v_const, v_pred)
        self.assertFalse(m["r2_valido"])
        self.assertTrue(math.isnan(m["r2"]))
        self.assertAlmostEqual(m["mse"], 0.0)

    def test_exporta_csvs_y_predicciones(self):
        exp = _exp_sintetico_weidmann("exp_out", 0.6, 3.0, n_frames=60)
        with tempfile.TemporaryDirectory() as tmp:
            salida = Path(tmp)
            ctx = ContextoPipeline(None, salida, ventana_suavizado=4)
            etapa = ModeladoVelocidadEspaciamiento()
            with contextlib.redirect_stdout(io.StringIO()):
                etapa.ejecutar([exp], ctx)
            params = pd.read_csv(salida / ARCHIVO_PARAMETROS)
            metricas = pd.read_csv(salida / ARCHIVO_METRICAS)
            res_res = pd.read_csv(salida / ARCHIVO_RESIDUOS_RESUMEN)
            pred = pd.read_csv(salida / CARPETA_MODELADO / "predicciones_exp_out.csv")

        self.assertGreater(len(params), 0)
        self.assertGreater(len(metricas), 0)
        self.assertGreater(len(res_res), 0)
        self.assertIn("residuo_weidmann", pred.columns)
        self.assertIn("residuo_lineal", pred.columns)

    def test_sin_datos_de_espaciamiento_no_falla(self):
        exp = Experimento("vacio")
        exp.espaciamiento = pd.DataFrame(columns=["id_peaton", "frame", "tiempo_s", "s_mean", "v"])
        etapa = ModeladoVelocidadEspaciamiento()
        with contextlib.redirect_stdout(io.StringIO()):
            etapa.ejecutar([exp], ContextoPipeline(None, None))
        self.assertTrue(etapa.parametros.empty)
        self.assertTrue(etapa.metricas.empty)

    def test_exige_espaciamiento_previo(self):
        exp = Experimento("sin_esp")
        with self.assertRaises(ValueError):
            ModeladoVelocidadEspaciamiento().ejecutar([exp], ContextoPipeline(None, None))


if __name__ == "__main__":
    unittest.main()
