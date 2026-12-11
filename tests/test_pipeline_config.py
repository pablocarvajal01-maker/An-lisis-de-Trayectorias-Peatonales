"""Pruebas de validación de configuración, manejo de errores del pipeline y persistencia JSON."""

import contextlib
import io
import json
import math
import tempfile
import unittest
from pathlib import Path

from pipeline.contexto import ContextoPipeline
from pipeline.etapa import EtapaPipeline
from pipeline.pipeline import Pipeline


class _EtapaFalla(EtapaPipeline[object, object]):
    def __init__(self, error: Exception) -> None:
        self._error = error

    def ejecutar(self, entrada: object, contexto: ContextoPipeline) -> object:
        raise self._error


class TestContextoPipeline(unittest.TestCase):
    def test_rechaza_fps_invalidos(self):
        for fps_malo in (0, -16.0, math.nan, math.inf, None, True):
            with self.assertRaises(ValueError, msg=f"fps={fps_malo!r}"):
                ContextoPipeline(None, None, fps=fps_malo)

    def test_rechaza_parametros_lab2_invalidos(self):
        with self.assertRaises(ValueError):
            ContextoPipeline(None, None, ventana_suavizado=0)
        with self.assertRaises(ValueError):
            ContextoPipeline(None, None, k_vecinos=0)
        with self.assertRaises(ValueError):
            ContextoPipeline(None, None, formato_figuras="jpg")
        with self.assertRaises(ValueError):
            ContextoPipeline(None, None, resolucion_grilla=0.0)
        with self.assertRaises(ValueError):
            ContextoPipeline(None, None, estrategia_validacion="aleatoria")
        for prop in (0.0, 1.0, -0.2, 1.5, math.nan):
            with self.assertRaises(ValueError):
                ContextoPipeline(None, None, proporcion_entrenamiento=prop)

    def test_normaliza_formato_figuras_y_rutas_str(self):
        ctx = ContextoPipeline("./data", "./results", formato_figuras="SVG")
        self.assertEqual(ctx.ruta_entrada, Path("./data"))
        self.assertEqual(ctx.ruta_salida, Path("./results"))
        self.assertEqual(ctx.formato_figuras, "svg")

    def test_guarda_configuracion_json(self):
        with tempfile.TemporaryDirectory() as tmp:
            salida = Path(tmp) / "out"
            ctx = ContextoPipeline(
                ruta_entrada=Path("./data"),
                ruta_salida=salida,
                fps=25.0,
                ventana_suavizado=8,
                k_vecinos=10,
                formato_figuras="svg",
                resolucion_grilla=0.25,
                estrategia_validacion="experimentos",
                proporcion_entrenamiento=0.75,
            )
            ruta = ctx.guardar_json()
            self.assertEqual(ruta, salida / "configuracion.json")
            datos = json.loads(ruta.read_text(encoding="utf-8"))
            self.assertEqual(datos["fps"], 25.0)
            self.assertEqual(datos["ventana_suavizado"], 8)
            self.assertEqual(datos["k_vecinos"], 10)
            self.assertEqual(datos["formato_figuras"], "svg")
            self.assertEqual(datos["resolucion_grilla"], 0.25)
            self.assertEqual(datos["estrategia_validacion"], "experimentos")
            self.assertEqual(datos["proporcion_entrenamiento"], 0.75)
            self.assertIn("fecha_ejecucion_utc", datos)


class TestManejoErroresPipeline(unittest.TestCase):
    def test_captura_errores_esperados_y_devuelve_false(self):
        ctx = ContextoPipeline(None, None)
        for error in (
            NotImplementedError("pendiente"),
            FileNotFoundError("no existe"),
            ValueError("dato malo"),
            RuntimeError("no convergio"),
        ):
            pipeline = Pipeline([_EtapaFalla(error)])
            stderr = io.StringIO()
            with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(stderr):
                ok = pipeline.ejecutar(ctx)
            self.assertFalse(ok)
            self.assertIn("_EtapaFalla", stderr.getvalue())


class TestCliYPersistenciaConfig(unittest.TestCase):
    def test_main_rechaza_fps_no_positivo(self):
        from main import main

        stderr = io.StringIO()
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(stderr):
            codigo = main(["--fps", "0"])
        self.assertEqual(codigo, 1)
        self.assertIn("Error de configuración", stderr.getvalue())

    def test_main_maneja_ruta_inexistente_sin_traceback(self):
        from main import main

        with tempfile.TemporaryDirectory() as tmp:
            entrada = Path(tmp) / "no_existe"
            salida = Path(tmp) / "out"
            stderr = io.StringIO()
            with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(stderr):
                codigo = main(["--input", str(entrada), "--output", str(salida)])
            self.assertEqual(codigo, 1)
            self.assertIn("CargaExperimentos", stderr.getvalue())
            self.assertFalse((salida / "configuracion.json").exists())

    def test_main_guarda_configuracion_json_en_exito(self):
        from main import main

        cabecera = "# <number> <frame> <x> [in m] <y> [in m] <z> [in m] <rot> [in rad] <id> <flag>"
        with tempfile.TemporaryDirectory() as tmp:
            entrada, salida = Path(tmp) / "data", Path(tmp) / "results"
            entrada.mkdir()
            lineas = [cabecera]
            for peaton in (1, 2):
                for frame in range(0, 64):
                    y = 4.0 - frame / 16
                    lineas.append(f"{peaton}\t{frame}\t{0.2 * peaton:.2f}\t{y:.4f}\t1.7\t0.0\t{peaton}\t1")
            (entrada / "uni_corr_500_99.txt").write_text("\n".join(lineas) + "\n", encoding="utf-8")

            with contextlib.redirect_stdout(io.StringIO()):
                codigo = main([
                    "--input", str(entrada),
                    "--output", str(salida),
                    "--ventana-suavizado", "12",
                    "--formato-figuras", "svg",
                ])
            self.assertEqual(codigo, 0)
            ruta_config = salida / "configuracion.json"
            self.assertTrue(ruta_config.is_file())
            config = json.loads(ruta_config.read_text(encoding="utf-8"))
            self.assertEqual(config["ventana_suavizado"], 12)
            self.assertEqual(config["formato_figuras"], "svg")
            self.assertEqual(config["fps"], 16.0)


if __name__ == "__main__":
    unittest.main()
