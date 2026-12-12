"""Pruebas de migración a Pandas/NumPy (C: espacial, colectivo, exportación) y flujo/densidad (K)."""

import contextlib
import io
import tempfile
import unittest
from pathlib import Path

import pandas as pd

from models.corredor import Corredor
from models.experimento import Experimento
from models.observacion import Observacion, a_tabla
from models.resultado_analisis import ResultadoAnalisis
from pipeline.contexto import ContextoPipeline
from stages.cinematica import AnalisisCinematico
from stages.colectivo import ComparacionExperimentos
from stages.espacial import AnalisisEspacial, calcular_grilla_ocupacion
from stages.estadistica import AnalisisEstadistico
from stages.exportacion import ExportacionResultados

FPS = 16.0


def _callado(etapa, entrada, contexto):
    with contextlib.redirect_stdout(io.StringIO()):
        return etapa.ejecutar(entrada, contexto)


class TestEspacialVectorizado(unittest.TestCase):
    def test_funciona_directamente_sobre_dataframe_en_ambos_sentidos(self):
        for y_ini, y_fin, sentido_esp in ((5.0, -5.0, -1), (-5.0, 5.0, 1)):
            signo = 1 if y_fin > y_ini else -1
            # 0.0625 m/frame a 16 fps = 1.0 m/s
            n = int(round(abs(y_fin - y_ini) / 0.0625))
            obs = [Observacion(1, f, 0.0, y_ini + signo * f * 0.0625, 1.7) for f in range(n + 1)]
            # peaton 2 aparece a mitad de zona y no debe contar en ninguna zona completa
            obs += [Observacion(2, f, 0.5, 3.0 - f * 0.0625, 1.7) for f in range(5)]
            exp = Experimento("esp", datos=a_tabla(obs))
            _callado(AnalisisEspacial(num_zonas=4), [exp], ContextoPipeline(None, None, FPS))
            self.assertEqual(exp.resultados_colectivos["sentido_avance"], sentido_esp)
            self.assertEqual(len(exp.zonas), 4)
            for zona in exp.resultados_colectivos["zonas"]:
                self.assertEqual(zona["peatones"], 1)
                self.assertAlmostEqual(zona["velocidad_media"], 1.0, places=6)

    def test_experimento_vacio_devuelve_zonas_en_cero(self):
        exp = Experimento("vacio", datos=a_tabla([]))
        _callado(AnalisisEspacial(num_zonas=4), [exp], ContextoPipeline(None, None, FPS))
        self.assertEqual(len(exp.zonas), 4)
        self.assertTrue((exp.zonas["peatones"] == 0).all())


class TestFlujoYDensidadAmpliado(unittest.TestCase):
    def test_flujo_especifico_rho_v_y_alineacion_con_frame_inicio_no_cero(self):
        # Corriente estacionaria: 1 peaton nuevo cada 1 s a 1.0 m/s de y=-3 a y=3, partiendo en frame 100
        fps = 10.0
        obs = []
        for p in range(25):
            frame0 = 100 + p * 10
            for k in range(61):
                obs.append(Observacion(p + 1, frame0 + k, 0.0, -3.0 + k * 0.1, 1.7))
        exp = Experimento("flujo_est", datos=a_tabla(obs))
        res = _callado(ComparacionExperimentos(), [exp], ContextoPipeline(None, None, fps))

        self.assertFalse(exp.serie_densidad.empty)
        self.assertIn("flujo_especifico_rho_v", exp.serie_densidad.columns)
        for s in exp.resultados_colectivos["serie_densidad"]:
            self.assertAlmostEqual(
                s["flujo_especifico_rho_v"], s["densidad"] * s["velocidad_media"], places=9
            )

        fila = res.comparacion["flujo_est"]
        # 1 peaton/s sobre ancho 5 m -> flujo especifico teorico = 0.20 p/(m·s)
        self.assertAlmostEqual(fila["flujo_especifico_rho_v_estacionario"], 0.2, places=6)
        self.assertAlmostEqual(fila["flujo_especifico_cruces_estacionario"], 0.2, places=6)
        self.assertAlmostEqual(fila["diferencia_flujo_especifico"], 0.0, places=6)

    def test_serie_flujo_evita_distorsion_de_cola_incompleta(self):
        # 24 peatones cruzando cada 1 s -> duracion total 23 s -> 2 ventanas completas de 10 s
        fps = 10.0
        obs = []
        for p in range(24):
            f0 = p * 10
            obs.append(Observacion(p + 1, f0, 0.0, -0.5, 1.7))
            obs.append(Observacion(p + 1, f0 + 10, 0.0, 0.5, 1.7))
        exp = Experimento("ventanas", datos=a_tabla(obs))
        _callado(ComparacionExperimentos(), [exp], ContextoPipeline(None, None, fps))

        serie_f = exp.resultados_colectivos["serie_flujo"]
        self.assertEqual(len(serie_f), 2)
        self.assertEqual(len(exp.serie_flujo), 2)
        for v in serie_f:
            self.assertEqual(v["ventana_completa"], 1)
            self.assertAlmostEqual(v["duracion_ventana"], 10.0)
            self.assertAlmostEqual(v["flujo"], 1.0, places=6)
            self.assertAlmostEqual(v["flujo_especifico_cruces"], 0.2, places=6)


class TestExportacionPandasYLimpieza(unittest.TestCase):
    def test_exporta_limpieza_y_datos_validados_cuando_estan_presentes(self):
        obs = [Observacion(1, 0, 0.1, 0.2, 1.7), Observacion(1, 1, 0.1, 0.3, 1.7)]
        exp = Experimento(
            "exp_limp",
            datos=a_tabla(obs),
            limpieza={"observaciones_iniciales": 100, "observaciones_finales": 95, "huecos_temporales": 2},
        )
        res = ResultadoAnalisis(experimentos=[exp], comparacion={"exp_limp": {"total_peatones": 1}})
        with tempfile.TemporaryDirectory() as tmp:
            salida = Path(tmp)
            _callado(ExportacionResultados(), res, ContextoPipeline(None, salida))
            limp = pd.read_csv(salida / "limpieza.csv")
            val = pd.read_csv(salida / "datos_validados" / "exp_limp.csv")
            mapa = pd.read_csv(salida / "mapa_calor_espacial.csv")
        self.assertEqual(len(limp), 1)
        self.assertEqual(limp["experimento"].iloc[0], "exp_limp")
        self.assertEqual(int(limp["huecos_temporales"].iloc[0]), 2)
        self.assertEqual(len(val), 2)
        self.assertEqual(list(val.columns), ["id_peaton", "frame", "x", "y", "z", "flag"])
        self.assertGreater(len(mapa), 0)
        self.assertIn("frecuencia_acumulada", mapa.columns)
        self.assertIn("densidad_instantanea_pico", mapa.columns)

    def test_grilla_ocupacion_distingue_frecuencia_acumulada_y_densidad_instantanea(self):
        obs = [
            Observacion(1, 0, 0.1, 0.1, 1.7),
            Observacion(1, 1, 0.1, 0.1, 1.7),
            Observacion(2, 1, 0.2, 0.2, 1.7),
            Observacion(3, 1, 0.3, 0.3, 1.7),
        ]
        grilla = calcular_grilla_ocupacion(a_tabla(obs), Corredor(), resolucion=0.5)
        self.assertEqual(grilla.n_frames, 2)
        self.assertEqual(grilla.frame_pico, 1)
        self.assertEqual(grilla.n_peatones_pico, 3)
        self.assertAlmostEqual(float(grilla.frecuencia.max()), 4.0)
        self.assertAlmostEqual(float(grilla.densidad_media.max()), 8.0)
        self.assertAlmostEqual(float(grilla.densidad_instantanea_pico.max()), 12.0)

    def test_exporta_serie_velocidad_temporal_y_enriquece_resumen_comparativo(self):
        obs = [Observacion(1, f, 0.1, f * 0.0625, 1.7) for f in range(32)]
        exp = Experimento("exp_full", datos=a_tabla(obs))
        ctx = ContextoPipeline(None, None, FPS)
        _callado(AnalisisCinematico(), [exp], ctx)
        _callado(AnalisisEstadistico(), [exp], ctx)
        res = _callado(ComparacionExperimentos(), [exp], ctx)

        fila = res.comparacion["exp_full"]
        self.assertIn("v_inst_mediana", fila)
        self.assertIn("pct_atipicos_inst", fila)
        self.assertIn("ocupacion_celda_max_obs", fila)
        self.assertIn("densidad_instantanea_pico_celda_max", fila)

        with tempfile.TemporaryDirectory() as tmp:
            salida = Path(tmp)
            _callado(ExportacionResultados(), res, ContextoPipeline(None, salida, FPS))
            serie = pd.read_csv(salida / "serie_velocidad_temporal.csv")
        self.assertGreater(len(serie), 0)
        self.assertIn("v_media", serie.columns)
        self.assertIn("a_t_media", serie.columns)
        self.assertIn("v_suav_k16_media", serie.columns)


if __name__ == "__main__":
    unittest.main()
