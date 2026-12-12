"""Reparte el trabajo por experimento entre procesos.

Levantar un proceso cuesta y en Windows hay que importar pandas de nuevo,
por eso solo se paraleliza cuando el trabajo es grande; con datos chicos corre en serie
"""

import os
from concurrent.futures import ProcessPoolExecutor
from concurrent.futures.process import BrokenProcessPool
from typing import Any, Callable, Sequence

# tope de procesos hijos: en Windows cada uno reimporta main.py (pandas, scipy) y
# reserva memoria virtual; con muchos a la vez se agota el archivo de paginacion
MAX_PROCESOS = 4


def mapear(
    funcion: Callable[..., Any],
    argumentos: Sequence[tuple],
    procesos: int | None = None,
) -> list[Any]:
    """[funcion(*a) for a in argumentos], en procesos si hay mas de uno disponible.

    procesos=None usa los nucleos de la maquina con tope en MAX_PROCESOS y en la cantidad
    de tareas; procesos=1 fuerza el modo en serie. Si se pide un numero explicito tambien
    se respeta el tope. El orden del resultado es el de los argumentos y las excepciones
    de la funcion se propagan con su mismo tipo. funcion tiene que poder pasarse a otro
    proceso (funcion de modulo o metodo de un objeto simple).
    """
    argumentos = list(argumentos)
    if procesos is None:
        procesos = os.cpu_count() or 1
    procesos = min(procesos, MAX_PROCESOS, len(argumentos))
    if procesos <= 1:
        return [funcion(*a) for a in argumentos]
    try:
        with ProcessPoolExecutor(max_workers=procesos) as pool:
            futuros = [pool.submit(funcion, *a) for a in argumentos]
            return [f.result() for f in futuros]
    except BrokenProcessPool:
        # si el sistema no deja crear procesos, se hace en serie igual
        return [funcion(*a) for a in argumentos]

def _guardar_csv(tabla: Any, ruta: Any, opciones: dict[str, Any]) -> None:
    tabla.to_csv(ruta, **opciones)


def guardar_csvs(
    tareas: Sequence[tuple[Any, Any, dict[str, Any]]],
    procesos: int | None = None,
    filas_minimas: int = 200_000,
) -> None:
    """Guarda varias tablas (tabla, ruta, opciones de to_csv) a la vez, una por proceso.

    to_csv es lo mas lento de las etapas que exportan millones de filas y no se acelera con
    hilos, pero cada archivo es independiente, asi que se reparten entre procesos. El archivo
    que sale es exactamente el mismo que con tabla.to_csv(ruta, **opciones). Con pocas filas
    en total se escribe en serie, porque levantar procesos cuesta mas que ganar.
    """
    tareas = list(tareas)
    if sum(len(t[0]) for t in tareas) < filas_minimas:
        procesos = 1
    mapear(_guardar_csv, tareas, procesos)
