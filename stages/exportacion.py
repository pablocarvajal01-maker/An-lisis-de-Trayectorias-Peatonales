"""Etapa de exportación de resultados mediante Pandas."""

from pathlib import Path

import pandas as pd

from models.experimento import Experimento
from models.resultado_analisis import ResultadoAnalisis
from pipeline.contexto import ContextoPipeline
from pipeline.etapa import EtapaPipeline
from pipeline.paralelo import guardar_csvs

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
        self._exportar(resultados, contexto.ruta_salida)

    def _exportar(self, resultados: ResultadoAnalisis, ruta_salida: Path) -> None:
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
    def _escribir_csv(ruta: Path, filas: list[Fila]) -> None:
        """Escribe la tabla en formato CSV usando Pandas con redondeo a 6 decimales."""
        if not filas:
            pd.DataFrame().to_csv(ruta, index=False, lineterminator="\n")
            return
        columnas = list(dict.fromkeys(columna for fila in filas for columna in fila))
        tabla = pd.DataFrame(filas, columns=columnas)
        for col in tabla.select_dtypes(include="floating").columns:
            tabla[col] = tabla[col].round(6)
        tabla.to_csv(ruta, index=False, lineterminator="\n")