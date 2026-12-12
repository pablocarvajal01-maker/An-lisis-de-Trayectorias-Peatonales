"""Pruebas de la etapa de visualización (figuras del informe)."""

import contextlib
import io
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from models.experimento import Experimento
from models.resultado_analisis import ResultadoAnalisis
from pipeline.contexto import ContextoPipeline
from stages.cinematica import AnalisisCinematico
from stages.modelado import ModeladoVelocidadEspaciamiento, modelo_weidmann
from stages.visualizacion import Visualizacion

FIGURAS = [
    "fig1_trayectorias",
    "fig2_histograma_velocidades",
    "fig3_caja_velocidades",
    "fig4_serie_velocidad",
    "fig5_mapa_ocupacion",
    "fig6_espaciamiento_velocidad",
    "fig7_residuos",
    "fig8_flujo_densidad",
]


def _experimento(codigo: str, fps: float | None = None, semilla: int = 0, prefijo: str = "uni_corr_500_") -> Experimento:
    """experimento sintetico con todo lo que dejan las etapas anteriores"""
    rng = np.random.default_rng(semilla)
    fps_real = fps or 16.0
    n_ped, n_frames = 30, 120

    filas = []
    for id_peaton in range(1, n_ped + 1):
        inicio = int(rng.integers(0, 40))
        v = rng.uniform(0.5, 1.4)
        pasos = np.arange(n_frames)
        filas.append(pd.DataFrame({
            "id_peaton": id_peaton,
            "frame": inicio + pasos,
            "x": rng.uniform(-2.0, 2.0) + rng.normal(0.0, 0.01, n_frames).cumsum(),
            "y": -5.0 + v / fps_real * pasos + rng.normal(0.0, 0.01, n_frames),
            "z": 1.7,
            "flag": 1,
        }))
    datos = pd.concat(filas, ignore_index=True).astype({"id_peaton": "int64", "frame": "int64", "flag": "int64"})
    datos = datos.sort_values(["id_peaton", "frame"]).reset_index(drop=True)

    exp = Experimento(prefijo + codigo, fps=fps, datos=datos)
    tramos = AnalisisCinematico.calcular_tramos(datos, fps_real)
    AnalisisCinematico.agregar_suavizado(tramos, [4, 16, 32])
    exp.cinematica = tramos
    exp.cinematica_peaton = AnalisisCinematico.resumir_por_peaton(tramos)

    # espaciamiento: mas denso (s menor) en los experimentos con codigo mayor
    nivel = int(codigo) if codigo.isdigit() else 1
    frames = np.repeat(np.arange(60), 3)
    s = rng.uniform(3.2 - 0.3 * nivel, 3.8 - 0.3 * nivel, size=len(frames))
    s = np.clip(s, 0.4, None)
    v_esp = np.clip(modelo_weidmann(s, 1.4, 0.8, 0.45) + rng.normal(0.0, 0.02, len(frames)), 0.01, None)
    exp.espaciamiento = pd.DataFrame({
        "id_peaton": np.tile([1, 2, 3], 60), "frame": frames, "tiempo_s": frames / fps_real,
        "x": 0.0, "y": 0.0, "n_peatones_frame": 15, "s_mean": s, "s_min": s * 0.7, "s_max": s * 1.3,
        "v": v_esp, "v_suav": v_esp, "t_v": frames / fps_real, "dt": 1.0 / fps_real,
    })

    rho = rng.uniform(0.2, 2.5, 60)
    vel = np.clip(1.4 - 0.4 * rho + rng.normal(0.0, 0.05, 60), 0.05, None)
    exp.serie_densidad = pd.DataFrame({
        "tiempo": np.arange(60.0), "peatones": rho * 4.0, "densidad": rho, "velocidad_media": vel,
        "flujo_especifico_rho_v": rho * vel, "estacionario": np.where((np.arange(60) >= 10) & (np.arange(60) < 50), 1, 0),
    })
    return exp


def _comparacion(exps: list[Experimento]) -> dict:
    out = {}
    for i, exp in enumerate(exps):
        rho = 0.3 + 0.3 * i
        out[exp.nombre] = {
            "densidad_estacionaria": rho,
            "flujo_especifico_rho_v_estacionario": rho * (1.4 - 0.4 * rho),
            "flujo_especifico_cruces_estacionario": rho * (1.4 - 0.4 * rho) * 1.02,
            "pct_tiempo_detenido_medio": 20.6 if i == len(exps) - 1 else 0.3,
        }
    return out


def _armar(codigos=("01", "02", "03", "04", "05", "06", "07", "08", "09"), prefijo="uni_corr_500_"):
    exps = [_experimento(c, fps=25.0 if c == "02" else None, semilla=i, prefijo=prefijo) for i, c in enumerate(codigos)]
    modelado = ModeladoVelocidadEspaciamiento(ajustar_por_experimento=False)
    with contextlib.redirect_stdout(io.StringIO()):
        modelado.ejecutar(exps, ContextoPipeline(None, None, ventana_suavizado=16, estrategia_validacion="experimentos"))
    return ResultadoAnalisis(experimentos=exps, comparacion=_comparacion(exps)), modelado


def _correr(resultado, modelado, salida, **opciones_contexto):
    etapa = Visualizacion(modelado)
    contexto = ContextoPipeline(None, salida, ventana_suavizado=16, **opciones_contexto)
    with contextlib.redirect_stdout(io.StringIO()):
        devuelto = etapa.ejecutar(resultado, contexto)
    return etapa, devuelto


class TestVisualizacion(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.resultado, cls.modelado = _armar()

    def test_genera_las_8_figuras_en_png(self):
        with tempfile.TemporaryDirectory() as tmp:
            etapa, _ = _correr(self.resultado, self.modelado, Path(tmp))
            for nombre in FIGURAS:
                ruta = Path(tmp) / "figuras" / f"{nombre}.png"
                self.assertTrue(ruta.is_file(), nombre)
                self.assertGreater(ruta.stat().st_size, 5_000, nombre)
        self.assertEqual(etapa.guardadas, FIGURAS)
        self.assertEqual(etapa.omitidas, [])
        self.assertEqual(etapa.fallidas, [])

    def test_respeta_el_formato_svg_y_la_resolucion_de_grilla(self):
        with tempfile.TemporaryDirectory() as tmp:
            etapa, _ = _correr(self.resultado, self.modelado, Path(tmp), formato_figuras="svg", resolucion_grilla=0.25)
            archivos = sorted(p.name for p in (Path(tmp) / "figuras").iterdir())
        self.assertEqual(archivos, sorted(f"{n}.svg" for n in FIGURAS))
        self.assertEqual(etapa.fallidas, [])

    def test_devuelve_el_mismo_resultado_sin_modificarlo(self):
        with tempfile.TemporaryDirectory() as tmp:
            _, devuelto = _correr(self.resultado, self.modelado, Path(tmp))
        self.assertIs(devuelto, self.resultado)

    def test_sin_ruta_de_salida_no_hace_nada(self):
        etapa = Visualizacion(self.modelado)
        with contextlib.redirect_stdout(io.StringIO()):
            devuelto = etapa.ejecutar(self.resultado, ContextoPipeline(None, None))
        self.assertIs(devuelto, self.resultado)
        self.assertEqual(etapa.guardadas, [])

    def test_sin_etapa_de_modelado_dibuja_igual_sin_curvas(self):
        with tempfile.TemporaryDirectory() as tmp:
            etapa, _ = _correr(self.resultado, None, Path(tmp))
            self.assertTrue((Path(tmp) / "figuras" / "fig6_espaciamiento_velocidad.png").is_file())
        self.assertEqual(etapa.fallidas, [])

    def test_una_figura_que_falla_no_detiene_a_las_demas(self):
        class ConFalla(Visualizacion):
            def _fig_histograma(self, *args, **kwargs):
                raise ValueError("falla de prueba")

        etapa = ConFalla(self.modelado)
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stderr(io.StringIO()) as err:
            with contextlib.redirect_stdout(io.StringIO()):
                etapa.ejecutar(self.resultado, ContextoPipeline(None, Path(tmp)))
            figuras = {p.stem for p in (Path(tmp) / "figuras").iterdir()}
        self.assertEqual(etapa.fallidas, ["fig2_histograma_velocidades"])
        self.assertIn("falla de prueba", err.getvalue())
        self.assertEqual(figuras, set(FIGURAS) - {"fig2_histograma_velocidades"})

    def test_sin_datos_omite_las_figuras_sin_fallar(self):
        vacios = [Experimento("uni_corr_500_01"), Experimento("uni_corr_500_02")]
        resultado = ResultadoAnalisis(experimentos=vacios, comparacion={})
        with tempfile.TemporaryDirectory() as tmp:
            etapa, _ = _correr(resultado, None, Path(tmp))
            self.assertEqual(list((Path(tmp) / "figuras").iterdir()), [])
        self.assertEqual(etapa.guardadas, [])
        self.assertEqual(etapa.fallidas, [])
        self.assertEqual(etapa.omitidas, FIGURAS)

    def test_si_no_hay_experimentos_con_esos_codigos_usa_los_primeros(self):
        resultado, modelado = _armar(("a", "b", "c"), prefijo="otro_")
        with tempfile.TemporaryDirectory() as tmp:
            etapa, _ = _correr(resultado, modelado, Path(tmp))
            self.assertTrue((Path(tmp) / "figuras" / "fig1_trayectorias.png").is_file())
            self.assertTrue((Path(tmp) / "figuras" / "fig4_serie_velocidad.png").is_file())
        self.assertEqual(etapa.fallidas, [])

    def test_elegir_por_codigo_sin_repetir(self):
        etapa = Visualizacion()
        exps = [Experimento(f"uni_corr_500_{c}") for c in ("01", "02", "05")]
        elegidos = etapa._elegir(exps, ("05", "01", "05", "09"))
        self.assertEqual([e.nombre[-2:] for e in elegidos], ["05", "01"])


if __name__ == "__main__":
    unittest.main()