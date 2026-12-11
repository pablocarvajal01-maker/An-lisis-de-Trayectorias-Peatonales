"""Etapa de carga de varios experimentos a DataFrames de pandas."""

import math
import re
from pathlib import Path

import numpy as np
import pandas as pd

from models.experimento import Experimento
from models.observacion import COLUMNAS_OBSERVACION, TIPOS_OBSERVACION
from pipeline.contexto import ContextoPipeline
from pipeline.etapa import EtapaPipeline
from pipeline.paralelo import mapear

COLUMNAS_ESPERADAS = ("number", "frame", "x", "y", "z", "rot", "id", "flag")

# Factor pa pasar cada unidad a metros, peeero los archivos 01-06 vienen en m
# y los 07-09 en cm, así que NO se puede asumir una sola unidad pa todos
UNIDAD_A_METROS = {"m": 1.0, "cm": 0.01, "mm": 0.001}

# Agarra cada "<columna>" con su "[in unidad]" si lo trae.
_COLUMNA_CON_UNIDAD = re.compile(r"<(\w+)>(?:\s*\[in\s+(\w+)\])?")

# el 02 viene en otro formato, 5 columnas separadas por tab, id frame x y z, sin flag y sin unidad, se asume m
# trae el fps en la cabecera, ej "# framerate: 25.00" si no lo trae se deberia usar el que viene por --fps
COLUMNAS_SIMPLES = ("id", "frame", "x", "y", "z")
# ademas el 02 trae el corredor girado lptm, el largo va en x y el ancho en y de 0 a 5 m
# se pasa al marco de los otros, ancho en x centrado en 0 y largo en y
ANCHO_CORREDOR = 5.0
_CABECERA_SIMPLE = re.compile(r"#\s*PersID\s+Frame\s+X\s+Y\s+Z", re.IGNORECASE)
_FRAMERATE = re.compile(r"#\s*framerate\s*:\s*([^\s]+)", re.IGNORECASE)


class CargaExperimentos(EtapaPipeline[None, list[Experimento]]):
    """Carga una colección de experimentos desde la ruta configurada."""

    def __init__(self, procesos: int | None = None, bytes_minimos_paralelo: int = 20_000_000) -> None:
        # procesos pa leer varios archivos a la vez (None = los nucleos, 1 = en serie);
        # con menos de bytes_minimos_paralelo bytes en total no vale la pena levantarlos
        self.procesos = procesos
        self.bytes_minimos_paralelo = bytes_minimos_paralelo

    def ejecutar(
        self,
        entrada: None,
        contexto: ContextoPipeline,
    ) -> list[Experimento]:
        """Carga los experimentos indicados por la configuracion"""
        rutas = self._listar_archivos(contexto.ruta_entrada)
        peso = sum(ruta.stat().st_size for ruta in rutas)
        procesos = self.procesos if peso >= self.bytes_minimos_paralelo else 1
        experimentos = mapear(self._cargar_archivo, [(ruta,) for ruta in rutas], procesos)
        for experimento in experimentos:
            print(f"  {experimento.nombre}: {len(experimento.datos)} observaciones")
            descartadas = experimento.limpieza.get("lineas_malformadas", 0)
            if descartadas:
                # no llegamos y las botamos, avisamos cuántas fueron
                print(f"    Ojo: traía {descartadas} líneas malformadas y las salté.")
            if experimento.fps is not None:
                print(f"    el archivo declara {experimento.fps:g} fps")
        return experimentos

    def _listar_archivos(self, ruta_entrada: Path) -> list[Path]:
        """Un archivo suelto o todos los .txt de una carpeta, ordenados por nombre"""
        if ruta_entrada.is_file():
            return [ruta_entrada]
        if not ruta_entrada.is_dir():
            raise FileNotFoundError(f"La ruta de entrada no existe: {ruta_entrada}")
        rutas = sorted(ruta_entrada.glob("*.txt"))
        if not rutas:
            raise FileNotFoundError(f"No hay archivos .txt en: {ruta_entrada}")
        return rutas

    def _cargar_archivo(self, ruta: Path) -> Experimento:
        """Lee un archivo y lo convierte en un experimento con su tabla de observaciones"""
        cabecera = self._lineas_de_cabecera(ruta)
        simple = any(_CABECERA_SIMPLE.match(linea) for linea in cabecera)
        escalas = {"x": 1.0, "y": 1.0, "z": 1.0} if simple else self._leer_escalas(ruta, cabecera)
        fps = self._leer_framerate(cabecera, ruta)
        datos, descartadas = self._leer_tabla(ruta, escalas, simple)
        return Experimento(
            nombre=ruta.stem,
            datos=datos,
            fps=fps,
            limpieza={"lineas_malformadas": descartadas},
        )

    @staticmethod
    def _lineas_de_cabecera(ruta: Path) -> list[str]:
        """Las lineas del principio hasta la primera con datos"""
        cabecera = []
        # newline=None, da lo mismo si el archivo viene con \r\n (Windows) o \n
        with open(ruta, encoding="utf-8", newline=None) as archivo:
            for linea in archivo:
                if linea.strip() and not linea.startswith("#"):
                    break
                cabecera.append(linea)
        return cabecera

    @staticmethod
    def _leer_escalas(ruta: Path, cabecera: list[str]) -> dict[str, float]:
        """Lee la primera línea y devuelve el factor a metros de x, y, z."""
        primera_linea = cabecera[0] if cabecera else ""
        columnas = _COLUMNA_CON_UNIDAD.findall(primera_linea)
        nombres = tuple(nombre for nombre, _ in columnas)
        if nombres != COLUMNAS_ESPERADAS:
            raise ValueError(
                f"{ruta.name}: las columnas {nombres} no son las esperadas {COLUMNAS_ESPERADAS}"
            )
        escalas = {}
        for nombre, unidad in columnas:
            if nombre in ("x", "y", "z"):
                if unidad not in UNIDAD_A_METROS:
                    raise ValueError(f"{ruta.name}: unidad desconocida '{unidad}' en la columna {nombre}")
                escalas[nombre] = UNIDAD_A_METROS[unidad]
        return escalas

    @staticmethod
    def _leer_framerate(cabecera: list[str], ruta: Path | None = None) -> float | None:
        """fps que declara el archivo en la cabecera, None si no dice"""
        origen = f"{ruta.name}: " if ruta is not None else ""
        for linea in cabecera:
            encontrado = _FRAMERATE.match(linea)
            if encontrado:
                bruto = encontrado.group(1)
                try:
                    fps = float(bruto)
                except ValueError as error:
                    raise ValueError(f"{origen}framerate inválido en cabecera: {bruto!r}") from error
                if not math.isfinite(fps) or fps <= 0:
                    raise ValueError(f"{origen}el framerate en cabecera debe ser finito y positivo, llegó: {fps!r}")
                return fps
        return None

    @staticmethod
    def _contar_lineas_de_datos(ruta: Path) -> int:
        with open(ruta, encoding="utf-8", newline=None) as archivo:
            return sum(1 for linea in archivo if linea.strip() and not linea.lstrip().startswith("#"))

    def _leer_tabla(self, ruta: Path, escalas: dict[str, float], simple: bool) -> tuple[pd.DataFrame, int]:
        """Devuelve la tabla de observaciones y cuantas lineas malformadas se descartaron

        pandas infiere los tipos; si una columna trae texto basura queda como object y solo esa
        se pasa a numero con to_numeric(errors="coerce"), lo que no es numero queda NaN y esa fila
        se descarta (convertir todo desde texto era casi 3 veces mas lento). las lineas con columnas
        de mas las salta read_csv, por eso las descartadas se cuentan contra el total de lineas con datos
        """
        nombres = COLUMNAS_SIMPLES if simple else COLUMNAS_ESPERADAS
        numeros = pd.read_csv(
            ruta, sep=r"\s+", comment="#", header=None, names=list(nombres),
            on_bad_lines="skip", encoding="utf-8", low_memory=False,
        )
        for columna in numeros.columns:
            if not pd.api.types.is_numeric_dtype(numeros[columna]):
                numeros[columna] = pd.to_numeric(numeros[columna], errors="coerce")
        usadas = ["id", "frame", "x", "y", "z"] if simple else ["number", "frame", "x", "y", "z", "flag"]
        enteras = ["id", "frame"] if simple else ["number", "frame", "flag"]
        # rechaza tanto NaN como inf/-inf para evitar errores numericos silenciosos
        validas = np.isfinite(numeros[usadas].to_numpy(dtype=float)).all(axis=1)
        # id, frame y flag tienen que ser enteros, un "1.5" en el frame es basura
        enteras_vals = numeros[enteras].to_numpy(dtype=float)
        enteras_finitas = np.where(np.isfinite(enteras_vals), enteras_vals, 0.0)
        validas &= np.all(enteras_finitas % 1 == 0, axis=1)
        numeros = numeros[validas]

        if simple:
            datos = pd.DataFrame({
                "id_peaton": numeros["id"],
                "frame": numeros["frame"],
                # el 02 viene girado: el ancho (y del archivo) pasa a x centrado en 0
                # y el largo (x del archivo) pasa a y
                "x": numeros["y"] * escalas["y"] - ANCHO_CORREDOR / 2,
                "y": numeros["x"] * escalas["x"],
                "z": numeros["z"] * escalas["z"],
                "flag": np.ones(len(numeros), dtype="int64"),
            })
        else:
            datos = pd.DataFrame({
                # columna 1 ("number"), no la 7 ("id"): esa trae -1 para mucha gente
                "id_peaton": numeros["number"],
                "frame": numeros["frame"],
                "x": numeros["x"] * escalas["x"],
                "y": numeros["y"] * escalas["y"],
                "z": numeros["z"] * escalas["z"],
                "flag": numeros["flag"],
            })
        datos = datos[COLUMNAS_OBSERVACION].astype(TIPOS_OBSERVACION).reset_index(drop=True)
        descartadas = self._contar_lineas_de_datos(ruta) - len(datos)
        return datos, descartadas