"""Reparte el trabajo por experimento entre procesos.

Levantar un proceso cuesta y en Windows hay que importar pandas de nuevo,
por eso solo se paraleliza cuando el trabajo es grande; con datos chicos corre en serie
"""

import os
from concurrent.futures import ProcessPoolExecutor
from concurrent.futures.process import BrokenProcessPool
from typing import Any, Callable, Sequence


def mapear(
    funcion: Callable[..., Any],
    argumentos: Sequence[tuple],
    procesos: int | None = None,
) -> list[Any]:
    """[funcion(*a) for a in argumentos], en procesos si hay mas de uno disponible.

    procesos=None usa los nucleos de la maquina (con tope en la cantidad de tareas) y
    procesos=1 fuerza el modo en serie. El orden del resultado es el de los argumentos y
    las excepciones de la funcion se propagan con su mismo tipo. funcion tiene que poder
    pasarse a otro proceso (funcion de modulo o metodo de un objeto simple)
    """
    argumentos = list(argumentos)
    if procesos is None:
        procesos = os.cpu_count() or 1
    procesos = min(procesos, len(argumentos))
    if procesos <= 1:
        return [funcion(*a) for a in argumentos]
    try:
        with ProcessPoolExecutor(max_workers=procesos) as pool:
            futuros = [pool.submit(funcion, *a) for a in argumentos]
            return [f.result() for f in futuros]
    except BrokenProcessPool:
        # si el sistema no deja crear procesos, se hace en serie igual
        return [funcion(*a) for a in argumentos]