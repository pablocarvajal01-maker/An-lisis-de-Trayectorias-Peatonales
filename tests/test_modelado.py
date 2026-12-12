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


def _nueve_experimentos(semilla_base: int = 0) -> list[Experimento]:
    """uni_corr_500_01..09 con espaciamientos que bajan de un experimento al siguiente."""
    return [
        _exp_sintetico_weidmann(
            f"uni_corr_500_{i:02d}", 3.0 - 0.28 * i, 3.6 - 0.28 * i, n_frames=30, semilla=semilla_base + i
        )
        for i in range(1, 10)
    ]


def _correr(exps, **kwargs):
    ctx = ContextoPipeline(None, None, ventana_suavizado=4, **kwargs)
    etapa = ModeladoVelocidadEspaciamiento(ajustar_por_experimento=False)
    with contextlib.redirect_stdout(io.StringIO()):
        etapa.ejecutar(exps, ctx)
    return etapa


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


class TestParticionPorExperimentos(unittest.TestCase):
    def test_ajusta_con_impares_evalua_con_pares_y_deja_el_09_aparte(self):
        exps = _nueve_experimentos()
        etapa = _correr(exps, estrategia_validacion="experimentos")

        self.assertEqual(etapa.estrategia_efectiva, "experimentos")
        self.assertEqual(
            etapa.experimentos_test,
            [f"uni_corr_500_{i:02d}" for i in (2, 4, 6, 8)],
        )
        self.assertEqual(etapa.experimentos_aparte, ["uni_corr_500_09"])
        esperado = {"01": "train", "03": "train", "05": "train", "07": "train",
                    "02": "test", "04": "test", "06": "test", "08": "test", "09": "aparte"}
        for exp in exps:
            conjuntos = set(exp.predicciones_modelado["conjunto"])
            self.assertEqual(conjuntos, {esperado[exp.nombre[-2:]]}, exp.nombre)

    def test_el_09_se_evalua_pero_no_influye_en_el_ajuste(self):
        base = _correr(_nueve_experimentos(), estrategia_validacion="experimentos")

        # se cambia el 09 por datos muy distintos: el ajuste global no tiene que moverse
        exps = _nueve_experimentos()
        raro = exps[-1].espaciamiento
        raro["v"] = 0.05
        alterado = _correr(exps, estrategia_validacion="experimentos")

        def params(etapa):
            f = etapa.parametros
            f = f[(f["alcance"] == "global") & (f["estrategia_validacion"] == "experimentos")]
            return f[["modelo", "parametro", "valor"]].reset_index(drop=True)

        pd.testing.assert_frame_equal(params(base), params(alterado))

        def metricas_aparte(etapa):
            m = etapa.metricas
            return m[(m["estrategia_validacion"] == "experimentos") & (m["conjunto"] == "aparte")]

        ap_base, ap_alt = metricas_aparte(base), metricas_aparte(alterado)
        self.assertEqual(set(ap_base["modelo"]), {"lineal", "weidmann"})
        self.assertTrue((ap_base["n"] == 90).all())  # 30 frames x 3 peatones
        # con datos distintos el error del 09 sí cambia
        self.assertTrue((ap_alt["rmse"].to_numpy() > ap_base["rmse"].to_numpy()).all())

    def test_guarda_las_dos_estrategias_para_compararlas(self):
        for principal, otra in (("experimentos", "bloques_temporales"), ("bloques_temporales", "experimentos")):
            etapa = _correr(_nueve_experimentos(), estrategia_validacion=principal)
            glob = etapa.metricas[etapa.metricas["alcance"] == "global"]
            self.assertEqual(set(glob["estrategia_validacion"]), {principal, otra})
            self.assertEqual(etapa.estrategias_ejecutadas, [principal, otra])
            self.assertEqual(etapa.estrategia_efectiva, principal)
            # cada estrategia trae sus propios parámetros y residuos
            par = etapa.parametros[etapa.parametros["alcance"] == "global"]
            self.assertEqual(set(par["estrategia_validacion"]), {principal, otra})
            res = etapa.resumen_residuos[etapa.resumen_residuos["alcance"] == "global"]
            self.assertEqual(set(res["estrategia_validacion"]), {principal, otra})
            # los bloques temporales usan todos los experimentos en train y en test
            m_bloques = glob[glob["estrategia_validacion"] == "bloques_temporales"]
            self.assertEqual(set(m_bloques["conjunto"]), {"train", "test"})
            self.assertEqual(set(etapa.ajustes_por_estrategia), {principal, otra})

    def test_las_predicciones_exportadas_son_las_de_la_estrategia_principal(self):
        exps = _nueve_experimentos()
        _correr(exps, estrategia_validacion="bloques_temporales")
        # en bloques temporales cada experimento aporta train y test
        self.assertEqual(set(exps[0].predicciones_modelado["conjunto"]), {"train", "test"})
        self.assertNotIn("aparte", set(exps[-1].predicciones_modelado["conjunto"]))

    def test_con_un_solo_experimento_corre_solo_la_estrategia_pedida(self):
        etapa = _correr([_exp_sintetico_weidmann("uni_corr_500_01", 0.6, 3.0, n_frames=60)],
                        estrategia_validacion="experimentos")
        self.assertEqual(etapa.estrategias_ejecutadas, ["bloques_temporales_respaldo"])
        self.assertEqual(set(etapa.metricas["estrategia_validacion"]), {"bloques_temporales_respaldo"})

    def test_si_los_nombres_no_calzan_usa_la_particion_estratificada(self):
        exps = [_exp_sintetico_weidmann(f"otro_{i}", 0.55 + 0.4 * i, 1.2 + 0.4 * i, n_frames=40, semilla=i)
                for i in range(5)]
        etapa = _correr(exps, estrategia_validacion="experimentos")
        self.assertEqual(len(etapa.experimentos_test), 1)
        self.assertEqual(etapa.experimentos_aparte, [])

    def test_sin_particion_fija_usa_la_estratificada(self):
        ctx = ContextoPipeline(None, None, estrategia_validacion="experimentos", ventana_suavizado=4)
        etapa = ModeladoVelocidadEspaciamiento(ajustar_por_experimento=False, particion_experimentos=None)
        with contextlib.redirect_stdout(io.StringIO()):
            etapa.ejecutar(_nueve_experimentos(), ctx)
        self.assertEqual(etapa.experimentos_aparte, [])
        self.assertEqual(len(etapa.experimentos_test), 2)  # round(9 * 0.2) = 2

    def test_lo_que_no_esta_en_ajuste_ni_en_test_queda_aparte(self):
        # sin el 05 ni el 07 cargados y con un 10 extra: el 10 no está listado, va aparte
        exps = [e for e in _nueve_experimentos() if e.nombre[-2:] not in ("05", "07")]
        exps.append(_exp_sintetico_weidmann("uni_corr_500_10", 0.5, 1.0, n_frames=30, semilla=99))
        etapa = _correr(exps, estrategia_validacion="experimentos")
        self.assertEqual(etapa.experimentos_aparte, ["uni_corr_500_09", "uni_corr_500_10"])
        self.assertEqual(etapa.experimentos_test, [f"uni_corr_500_{i:02d}" for i in (2, 4, 6, 8)])

    def test_exporta_ambas_estrategias_en_los_csv(self):
        with tempfile.TemporaryDirectory() as tmp:
            salida = Path(tmp)
            ctx = ContextoPipeline(None, salida, estrategia_validacion="experimentos", ventana_suavizado=4)
            etapa = ModeladoVelocidadEspaciamiento(ajustar_por_experimento=False)
            with contextlib.redirect_stdout(io.StringIO()):
                etapa.ejecutar(_nueve_experimentos(), ctx)
            metricas = pd.read_csv(salida / ARCHIVO_METRICAS)
            pred_09 = pd.read_csv(salida / CARPETA_MODELADO / "predicciones_uni_corr_500_09.csv")
        self.assertEqual(set(metricas["estrategia_validacion"]), {"experimentos", "bloques_temporales"})
        self.assertIn("aparte", set(metricas["conjunto"]))
        self.assertEqual(set(pred_09["conjunto"]), {"aparte"})

    def test_resumen_impreso_muestra_las_dos_estrategias_y_el_aparte(self):
        ctx = ContextoPipeline(None, None, estrategia_validacion="experimentos", ventana_suavizado=4)
        etapa = ModeladoVelocidadEspaciamiento(ajustar_por_experimento=False)
        salida = io.StringIO()
        with contextlib.redirect_stdout(salida):
            etapa.ejecutar(_nueve_experimentos(), ctx)
        texto = salida.getvalue()
        self.assertIn("Modelado global [experimentos", texto)
        self.assertIn("Modelado global [bloques_temporales", texto)
        self.assertIn("aparte (n=90)", texto)


if __name__ == "__main__":
    unittest.main()