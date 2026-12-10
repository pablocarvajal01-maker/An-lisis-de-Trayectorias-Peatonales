"""Etapa de preparación de trayectorias a partir de la tabla validada."""

import numpy as np

from models.experimento import Experimento
from models.observacion import a_observaciones
from models.trayectoria import Trayectoria
from pipeline.contexto import ContextoPipeline
from pipeline.etapa import EtapaPipeline


class PreparacionTrayectorias(EtapaPipeline[list[Experimento], list[Experimento]]):
    """Reconstruye una Trayectoria por peaton desde el DataFrame del experimento.

    Las trayectorias como objetos se mantienen mientras las etapas siguientes se
    migran a pandas; mas adelante quedan solo pa la comparacion con el Lab 1.
    """

    def __init__(self, min_observaciones: int = 2) -> None:
        self.min_observaciones = min_observaciones

    def ejecutar(
        self,
        experimentos: list[Experimento],
        contexto: ContextoPipeline,
    ) -> list[Experimento]:
        for exp in experimentos:
            exp.trayectorias = self._reconstruir_trayectorias(exp)
            print(f"  {exp.nombre}: {len(exp.trayectorias)} trayectorias reconstruidas.")
        return experimentos

    def _reconstruir_trayectorias(self, experimento: Experimento) -> list[Trayectoria]:
        """Una trayectoria por peaton, ordenadas por id y con sus observaciones por frame"""
        datos = experimento.datos.sort_values(["id_peaton", "frame"], kind="stable")
        if datos.empty:
            return []
        # se crean todas las observaciones de una pasada y se cortan donde cambia el id
        observaciones = a_observaciones(datos)
        ids = datos["id_peaton"].to_numpy()
        cortes = np.flatnonzero(ids[1:] != ids[:-1]) + 1
        limites = zip(np.concatenate(([0], cortes)), np.concatenate((cortes, [len(ids)])))
        return [
            Trayectoria(id_peaton=int(ids[ini]), observaciones=observaciones[ini:fin])
            for ini, fin in limites
            if fin - ini >= self.min_observaciones
        ]