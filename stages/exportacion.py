"""Etapa de exportación de resultados mediante Pandas."""

from pathlib import Path

import numpy as np
import pandas as pd

from models.corredor import Corredor
from models.experimento import Experimento
from models.resultado_analisis import ResultadoAnalisis
from pipeline.contexto import ContextoPipeline
from pipeline.etapa import EtapaPipeline
from pipeline.paralelo import guardar_csvs
from stages.espacial import calcular_grilla_ocupacion

# una fila es un dict columna -> valor, cada tabla es una lista de filas
Fila = dict[str, object]


class ExportacionResultados(EtapaPipeline[ResultadoAnalisis, None]):
    """Exporta los resultados de los experimentos y su comparación."""

    def __init__(self, exportar_datos_validados: bool = True) -> None:
        self.exportar_datos_validados = exportar_datos_validados

    def ejecutar(
        self,
        resultados: ResultadoAnalisis,
        contexto: ContextoPipeline,
    ) -> None:
        """Guarda los resultados en la ruta de salida configurada."""
        self._exportar(resultados, contexto.ruta_salida, contexto.resolucion_grilla)

    def _exportar(
        self,
        resultados: ResultadoAnalisis,
        ruta_salida: Path,
        resolucion_grilla: float = 0.5,
    ) -> None:
        """Exporta los resultados a la ruta indicada usando DataFrames de Pandas."""
        ruta_salida.mkdir(parents=True, exist_ok=True)
        experimentos = resultados.experimentos

        tablas = {
            "individual.csv": self._filas_individuales(experimentos),
            "zonas.csv": self._filas_zonas(experimentos),
            "densidad.csv": self._filas_densidad(experimentos),
            "flujo.csv": self._filas_flujo(experimentos),
            "resumen_experimentos.csv": self._filas_resumen(resultados),
        }
        filas_limpieza = self._filas_limpieza(experimentos)
        if filas_limpieza:
            tablas["limpieza.csv"] = filas_limpieza

        for nombre, filas in tablas.items():
            self._escribir_csv(ruta_salida / nombre, filas)
            print(f"  {nombre}: {len(filas)} filas")

        serie_vel = self._tabla_velocidad_temporal(experimentos)
        if not serie_vel.empty:
            self._escribir_dataframe(ruta_salida / "serie_velocidad_temporal.csv", serie_vel)
            print(f"  serie_velocidad_temporal.csv: {len(serie_vel)} filas")

        mapa_calor = self._tabla_mapa_calor(experimentos, resolucion_grilla)
        if not mapa_calor.empty:
            self._escribir_dataframe(ruta_salida / "mapa_calor_espacial.csv", mapa_calor)
            print(f"  mapa_calor_espacial.csv: {len(mapa_calor)} filas")

        if self.exportar_datos_validados:
            self._exportar_datos_validados(experimentos, ruta_salida)

        print(f"  resultados guardados en {ruta_salida}")

    @staticmethod
    def _exportar_datos_validados(experimentos: list[Experimento], ruta_salida: Path) -> None:
        """Guarda los datos procesados y validados por experimento en datos_validados/."""
        con_datos = [exp for exp in experimentos if not exp.datos.empty]
        if not con_datos:
            return
        carpeta = ruta_salida / "datos_validados"
        carpeta.mkdir(parents=True, exist_ok=True)
        tareas = []
        for exp in con_datos:
            tabla = exp.datos.copy()
            for col in tabla.select_dtypes(include="floating").columns:
                tabla[col] = tabla[col].round(6)
            tareas.append((tabla, carpeta / f"{exp.nombre}.csv", {"index": False, "lineterminator": "\n"}))
        # son varios millones de filas en total: se escriben en procesos
        guardar_csvs(tareas)
        print(f"  datos_validados/: {len(con_datos)} archivos exportados")

    @staticmethod
    def _filas_individuales(experimentos: list[Experimento]) -> list[Fila]:
        """una fila por peatón con todos sus indicadores"""
        return [
            {"experimento": exp.nombre, "id_peaton": id_peaton, **indicadores}
            for exp in experimentos
            for id_peaton, indicadores in sorted(exp.resultados_individuales.items())
        ]

    @staticmethod
    def _filas_zonas(experimentos: list[Experimento]) -> list[Fila]:
        """una fila por zona de cada experimento"""
        return [
            {
                "experimento": exp.nombre,
                "sentido_avance": exp.resultados_colectivos.get("sentido_avance"),
                **zona,
            }
            for exp in experimentos
            for zona in exp.resultados_colectivos.get("zonas", [])
        ]

    @staticmethod
    def _filas_densidad(experimentos: list[Experimento]) -> list[Fila]:
        """la densidad, velocidad y q = ρ·v segundo a segundo de cada experimento"""
        return [
            {"experimento": exp.nombre, **muestra}
            for exp in experimentos
            for muestra in exp.resultados_colectivos.get("serie_densidad", [])
        ]

    @staticmethod
    def _filas_flujo(experimentos: list[Experimento]) -> list[Fila]:
        """el flujo por la línea de medición en ventanas de tiempo de cada experimento"""
        return [
            {"experimento": exp.nombre, **muestra}
            for exp in experimentos
            for muestra in exp.resultados_colectivos.get("serie_flujo", [])
        ]

    @staticmethod
    def _filas_resumen(resultados: ResultadoAnalisis) -> list[Fila]:
        """una fila por experimento con los indicadores de la comparación"""
        return [
            {"experimento": nombre, **indicadores}
            for nombre, indicadores in resultados.comparacion.items()
        ]

    @staticmethod
    def _filas_limpieza(experimentos: list[Experimento]) -> list[Fila]:
        """una fila por experimento documentando las decisiones de validación y limpieza"""
        return [
            {"experimento": exp.nombre, **exp.limpieza}
            for exp in experimentos
            if exp.limpieza
        ]

    @staticmethod
    def _tabla_velocidad_temporal(experimentos: list[Experimento]) -> pd.DataFrame:
        """Resume por segundo y experimento la rapidez original, suavizada y aceleración tangencial."""
        partes: list[pd.DataFrame] = []
        for exp in experimentos:
            cin = getattr(exp, "cinematica", None)
            if cin is None or cin.empty:
                continue
            segundos = np.floor(cin["t_v"].to_numpy(dtype=float)).astype(int)
            cols_suav = sorted(c for c in cin.columns if c.startswith("v_suav_k"))
            agregaciones: dict[str, tuple[str, str]] = {
                "n_tramos": ("v", "size"),
                "v_media": ("v", "mean"),
                "v_mediana": ("v", "median"),
                "v_std": ("v", "std"),
                "a_t_media": ("a_t", "mean"),
                "a_t_std": ("a_t", "std"),
            }
            for col in cols_suav:
                agregaciones[f"{col}_media"] = (col, "mean")
            resumen = (
                cin.assign(tiempo_s=segundos)
                .groupby("tiempo_s", sort=True)
                .agg(**agregaciones)
                .reset_index()
            )
            resumen.insert(0, "experimento", exp.nombre)
            partes.append(resumen)
        if not partes:
            return pd.DataFrame()
        return pd.concat(partes, ignore_index=True)

    @staticmethod
    def _tabla_mapa_calor(experimentos: list[Experimento], resolucion_grilla: float) -> pd.DataFrame:
        """Agrega espacialmente la ocupación por celda (frecuencia acumulada y densidad instantánea pico)."""
        corredor = Corredor()
        partes = [
            calcular_grilla_ocupacion(exp.datos, corredor, resolucion_grilla).a_dataframe(exp.nombre)
            for exp in experimentos
            if not exp.datos.empty
        ]
        partes = [p for p in partes if not p.empty]
        if not partes:
            return pd.DataFrame()
        return pd.concat(partes, ignore_index=True)

    @staticmethod
    def _escribir_dataframe(ruta: Path, tabla: pd.DataFrame) -> None:
        copia = tabla.copy()
        for col in copia.select_dtypes(include="floating").columns:
            copia[col] = copia[col].round(6)
        copia.to_csv(ruta, index=False, lineterminator="\n")

    @staticmethod
    def _escribir_csv(ruta: Path, filas: list[Fila]) -> None:
        """Escribe la tabla en formato CSV usando Pandas con redondeo a 6 decimales."""
        if not filas:
            pd.DataFrame().to_csv(ruta, index=False, lineterminator="\n")
            return
        columnas = list(dict.fromkeys(columna for fila in filas for columna in fila))
        tabla = pd.DataFrame(filas, columns=columnas)
        ExportacionResultados._escribir_dataframe(ruta, tabla)