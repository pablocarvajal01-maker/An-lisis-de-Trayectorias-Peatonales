"""Etapa de análisis colectivo (flujo, densidad y relación fundamental q = ρ·v)."""

from typing import Any

import numpy as np
import pandas as pd

from models.corredor import Corredor
from models.experimento import Experimento
from models.resultado_analisis import ResultadoAnalisis
from pipeline.contexto import ContextoPipeline
from pipeline.etapa import EtapaPipeline
from stages.espacial import calcular_grilla_ocupacion


class ComparacionExperimentos(EtapaPipeline[list[Experimento], ResultadoAnalisis]):
    """Calcula densidad, flujo por cruces, relación fundamental q = ρ·v y resumen comparativo."""

    def __init__(self, corredor: Corredor | None = None) -> None:
        # misma geometria que el analisis espacial (ver models/corredor.py)
        self.corredor = corredor or Corredor()

    def ejecutar(
        self,
        experimentos: list[Experimento],
        contexto: ContextoPipeline,
    ) -> ResultadoAnalisis:
        comparacion: dict[str, dict[str, Any]] = {}

        for exp in experimentos:
            fps = exp.fps_efectivo(contexto.fps)
            datos = exp.tabla_datos()
            densidad, flujo, serie, cruces, frame_inicio, frame_fin, cuadros = self._calcular_indicadores(
                exp, datos, fps
            )
            densidad_maxima = max((s["densidad"] for s in serie), default=0.0)
            # flujo especifico medido por cruces de linea: J / ancho [p/(m·s)]
            flujo_especifico = flujo / self.corredor.ancho
            densidad_estacionaria, velocidad_estacionaria = self._resumir_estado_estacionario(serie)

            # relación fundamental q = ρ·v y flujo de cruces en el MISMO intervalo estacionario
            (
                q_est_medio,
                q_est_producto,
                j_est_total,
                j_est_especifico,
            ) = self._comparar_flujos_en_meseta(serie, cruces, frame_inicio, frame_fin, cuadros, fps)
            dif_flujo_esp = q_est_medio - j_est_especifico

            serie_flujo = self._calcular_serie_flujo_desde_cruces(cruces)
            total_peatones = int(datos["id_peaton"].nunique()) if not datos.empty else len(exp.trayectorias)

            exp.serie_densidad = pd.DataFrame(serie)
            exp.serie_flujo = pd.DataFrame(serie_flujo)
            exp.resultados_colectivos["densidad_media"] = densidad
            exp.resultados_colectivos["densidad_maxima"] = densidad_maxima
            exp.resultados_colectivos["serie_densidad"] = serie
            exp.resultados_colectivos["flujo_medio"] = flujo
            exp.resultados_colectivos["flujo_especifico"] = flujo_especifico
            exp.resultados_colectivos["flujo_especifico_rho_v_estacionario"] = q_est_medio
            exp.resultados_colectivos["flujo_especifico_producto_estacionario"] = q_est_producto
            exp.resultados_colectivos["flujo_cruces_estacionario"] = j_est_total
            exp.resultados_colectivos["flujo_especifico_cruces_estacionario"] = j_est_especifico
            exp.resultados_colectivos["diferencia_flujo_especifico"] = dif_flujo_esp
            exp.resultados_colectivos["serie_flujo"] = serie_flujo

            comparacion[exp.nombre] = {
                "total_peatones": total_peatones,
                "densidad_media": densidad,
                "densidad_maxima": densidad_maxima,
                "flujo_medio": flujo,
                "flujo_especifico": flujo_especifico,
                "densidad_estacionaria": densidad_estacionaria,
                "velocidad_estacionaria": velocidad_estacionaria,
                "flujo_especifico_rho_v_estacionario": q_est_medio,
                "flujo_especifico_producto_estacionario": q_est_producto,
                "flujo_cruces_estacionario": j_est_total,
                "flujo_especifico_cruces_estacionario": j_est_especifico,
                "diferencia_flujo_especifico": dif_flujo_esp,
                # promedios de los indicadores individuales de todos los peatones
                "velocidad_media": self._promedio_individual(exp, "velocidad_media"),
                "distancia_media": self._promedio_individual(exp, "distancia_total"),
                "tiempo_medio": self._promedio_individual(exp, "tiempo_total"),
                "eficiencia_media": self._promedio_individual(exp, "eficiencia"),
                "pct_tiempo_detenido_medio": self._promedio_individual(exp, "pct_tiempo_detenido"),
                **self._indicadores_comparativos_lab2(exp, datos, contexto.resolucion_grilla),
            }
            print(
                f"  {exp.nombre}: análisis colectivo (Densidad: {densidad:.3f} p/m², máx {densidad_maxima:.3f} p/m², "
                f"Flujo cruces J: {flujo:.3f} p/s [{flujo_especifico:.3f} p/(m·s)], "
                f"meseta q=ρ·v: {q_est_medio:.3f} vs J_est/W: {j_est_especifico:.3f} p/(m·s))"
            )
            c = comparacion[exp.nombre]
            print(
                f"    estacionario: {densidad_estacionaria:.2f} p/m² a {velocidad_estacionaria:.2f} m/s | "
                f"por peaton: v = {c['velocidad_media']:.2f} m/s, {c['distancia_media']:.1f} m, "
                f"{c['tiempo_medio']:.1f} s, detenido {c['pct_tiempo_detenido_medio']:.1f} %"
            )

        return ResultadoAnalisis(experimentos=experimentos, comparacion=comparacion)

    def _calcular_indicadores(
        self,
        experimento: Experimento,
        datos: pd.DataFrame,
        fps: float,
    ) -> tuple[float, float, list[dict[str, float]], list[float], int, int, int]:
        if datos.empty:
            return 0.0, 0.0, [], [], 0, 0, max(1, round(fps))

        serie, frame_inicio, frame_fin, cuadros = self._calcular_serie_densidad(datos, fps)
        con_gente = [s["densidad"] for s in serie if s["densidad"] > 0]

        # flujo = peatones que cruzan la linea / tiempo (desde el primer cruce al ultimo)
        cruces = self._calcular_cruces_desde_datos(datos, fps)
        tiempo_cruzando = cruces[-1] - cruces[0] if len(cruces) > 1 else 0.0

        densidad = sum(con_gente) / len(con_gente) if con_gente else 0.0
        flujo = (len(cruces) - 1) / tiempo_cruzando if tiempo_cruzando > 0 else 0.0

        return densidad, flujo, serie, cruces, frame_inicio, frame_fin, cuadros

    def _calcular_serie_densidad(
        self,
        datos: pd.DataFrame,
        fps: float,
    ) -> tuple[list[dict[str, float]], int, int, int]:
        """Densidad [p/m²], velocidad media [m/s] y q = ρ·v [p/(m·s)] segundo a segundo."""
        area = self.corredor.area_medicion
        cuadros = max(1, round(fps))
        frame_inicio = int(datos["frame"].min())
        frame_fin = int(datos["frame"].max())
        total_segundos = (frame_fin - frame_inicio) // cuadros + 1

        en_area = datos[
            (datos["x"] >= self.corredor.x_min)
            & (datos["x"] <= self.corredor.x_max)
            & (datos["y"] >= self.corredor.y_medicion_min)
            & (datos["y"] < self.corredor.y_medicion_max)
        ]

        obs_por_seg = np.zeros(total_segundos, dtype=float)
        vel_media_arr = np.zeros(total_segundos, dtype=float)

        if not en_area.empty:
            segundos = ((en_area["frame"].to_numpy() - frame_inicio) // cuadros).astype(int)
            obs_por_seg = np.bincount(segundos, minlength=total_segundos).astype(float)

            extremos = (
                en_area.assign(segundo=segundos)
                .groupby(["segundo", "id_peaton"], sort=False)
                .agg(
                    frame_ini=("frame", "first"),
                    frame_fin=("frame", "last"),
                    y_ini=("y", "first"),
                    y_fin=("y", "last"),
                )
            )
            min_frames = max(1, cuadros // 2)
            delta_f = extremos["frame_fin"] - extremos["frame_ini"]
            validos = extremos[delta_f >= min_frames]
            if not validos.empty:
                dt = (validos["frame_fin"] - validos["frame_ini"]).to_numpy(dtype=float) / fps
                vels = np.abs((validos["y_fin"] - validos["y_ini"]).to_numpy(dtype=float)) / dt
                vel_por_seg = (
                    pd.Series(vels, index=validos.index.get_level_values("segundo"))
                    .groupby(level=0)
                    .mean()
                )
                vel_media_arr[vel_por_seg.index.to_numpy(dtype=int)] = vel_por_seg.to_numpy(dtype=float)

        segundos_idx = np.arange(total_segundos)
        frames_en_segundo = np.minimum(cuadros, frame_fin - frame_inicio - segundos_idx * cuadros + 1)
        peatones_medios = obs_por_seg / frames_en_segundo
        densidades = peatones_medios / area
        tiempos = segundos_idx * cuadros / fps
        flujos_rho_v = densidades * vel_media_arr

        serie = [
            {
                "tiempo": float(tiempos[i]),
                "peatones": float(peatones_medios[i]),
                "densidad": float(densidades[i]),
                "velocidad_media": float(vel_media_arr[i]),
                "flujo_especifico_rho_v": float(flujos_rho_v[i]),
            }
            for i in range(total_segundos)
        ]
        return serie, frame_inicio, frame_fin, cuadros

    def _calcular_cruces(
        self,
        experimento: Experimento,
        fps: float,
    ) -> list[float]:
        """Instantes [s] en que cada peatón cruza la línea de flujo, ordenados."""
        return self._calcular_cruces_desde_datos(experimento.tabla_datos(), fps)

    def _calcular_cruces_desde_datos(
        self,
        datos: pd.DataFrame,
        fps: float,
    ) -> list[float]:
        """Calcula vectorizadamente el primer cruce de la línea y = y_linea_flujo por peatón."""
        if len(datos) < 2:
            return []
        linea = self.corredor.y_linea_flujo
        ids = datos["id_peaton"].to_numpy()
        frames = datos["frame"].to_numpy()
        ys = datos["y"].to_numpy(dtype=float)

        mismo_peaton = ids[1:] == ids[:-1]
        y_a, y_b = ys[:-1], ys[1:]
        cruza = mismo_peaton & ((y_a - linea) * (y_b - linea) <= 0.0) & (y_a != y_b)
        idx = np.flatnonzero(cruza)
        if len(idx) == 0:
            return []

        # solo el primer cruce de cada peatón (datos ya ordenados por id_peaton y frame)
        ids_cruce = ids[idx]
        primero = np.empty(len(idx), dtype=bool)
        primero[0] = True
        primero[1:] = ids_cruce[1:] != ids_cruce[:-1]
        idx_primero = idx[primero]

        y_a_p, y_b_p = y_a[idx_primero], y_b[idx_primero]
        f_a_p, f_b_p = frames[idx_primero], frames[idx_primero + 1]
        fraccion = (linea - y_a_p) / (y_b_p - y_a_p)
        tiempos = (f_a_p + fraccion * (f_b_p - f_a_p)) / fps
        return sorted(float(t) for t in tiempos)

    def _calcular_serie_flujo(
        self,
        experimento: Experimento,
        fps: float,
        ventana: float = 10.0,
    ) -> list[dict[str, float]]:
        """Flujo [p/s] y flujo específico [p/(m·s)] en ventanas de tiempo."""
        return self._calcular_serie_flujo_desde_cruces(self._calcular_cruces(experimento, fps), ventana)

    def _calcular_serie_flujo_desde_cruces(
        self,
        cruces: list[float],
        ventana: float = 10.0,
    ) -> list[dict[str, float]]:
        """Construye la serie temporal de flujo por cruces sin distorsionar ventanas incompletas.

        Si el experimento cubre al menos una ventana completa, se exportan solo ventanas
        completas de duración exacta `ventana` (evitando caídas o picos artificiales en la
        cola final incompleta). Si toda la serie dura menos que `ventana`, se exporta una
        única ventana marcada con `ventana_completa = 0`.
        """
        if not cruces:
            return []
        cruces_arr = np.asarray(cruces, dtype=float)
        inicio = float(cruces_arr[0])
        fin = float(cruces_arr[-1])
        duracion_total = fin - inicio
        n_completas = int(duracion_total // ventana)
        ancho = self.corredor.ancho

        if n_completas >= 1:
            dentro = cruces_arr[cruces_arr < inicio + n_completas * ventana]
            indices = np.floor((dentro - inicio) / ventana).astype(int)
            indices = np.clip(indices, 0, n_completas - 1)
            conteos = np.bincount(indices, minlength=n_completas)
            return [
                {
                    "tiempo": float(inicio + i * ventana),
                    "cruces": int(conteos[i]),
                    "duracion_ventana": float(ventana),
                    "ventana_completa": 1,
                    "flujo": float(conteos[i] / ventana),
                    "flujo_especifico_cruces": float(conteos[i] / (ventana * ancho)),
                }
                for i in range(n_completas)
            ]

        # experimento más corto que una ventana completa (ej. datos sintéticos cortos)
        duracion_ef = duracion_total if duracion_total > 0 else float(ventana)
        conteo = int(len(cruces_arr))
        flujo = float(conteo / duracion_ef)
        return [
            {
                "tiempo": inicio,
                "cruces": conteo,
                "duracion_ventana": float(duracion_ef),
                "ventana_completa": 0,
                "flujo": flujo,
                "flujo_especifico_cruces": float(flujo / ancho),
            }
        ]

    def _comparar_flujos_en_meseta(
        self,
        serie: list[dict[str, float]],
        cruces: list[float],
        frame_inicio: int,
        frame_fin: int,
        cuadros: int,
        fps: float,
    ) -> tuple[float, float, float, float]:
        """Compara q = ρ·v y J/W exactamente sobre el intervalo temporal de la meseta."""
        meseta_idx = [i for i, s in enumerate(serie) if s.get("estacionario") == 1]
        if not meseta_idx:
            return 0.0, 0.0, 0.0, 0.0

        ini, fin = meseta_idx[0], meseta_idx[-1]
        meseta = serie[ini : fin + 1]
        dens_est = float(np.mean([s["densidad"] for s in meseta]))
        vel_est = float(np.mean([s["velocidad_media"] for s in meseta]))
        q_est_medio = float(
            np.mean([s.get("flujo_especifico_rho_v", s["densidad"] * s["velocidad_media"]) for s in meseta])
        )
        q_est_producto = dens_est * vel_est

        # alinea la ventana de la meseta al eje temporal absoluto de los cruces (frame / fps)
        t_abs_ini = (frame_inicio + ini * cuadros) / fps
        t_abs_fin = min(frame_inicio + (fin + 1) * cuadros, frame_fin + 1) / fps
        duracion_meseta = t_abs_fin - t_abs_ini
        if duracion_meseta <= 0 or not cruces:
            return q_est_medio, q_est_producto, 0.0, 0.0

        cruces_arr = np.asarray(cruces, dtype=float)
        n_meseta = int(np.sum((cruces_arr >= t_abs_ini) & (cruces_arr < t_abs_fin)))
        j_est_total = n_meseta / duracion_meseta
        j_est_especifico = j_est_total / self.corredor.ancho
        return q_est_medio, q_est_producto, float(j_est_total), float(j_est_especifico)

    @staticmethod
    def _resumir_estado_estacionario(
        serie: list[dict[str, float]],
        fraccion: float = 0.8,
    ) -> tuple[float, float]:
        """Marca los segundos de la meseta y devuelve su densidad y velocidad medias."""
        con_gente = sorted(s["densidad"] for s in serie if s["densidad"] > 0)
        if not con_gente:
            return 0.0, 0.0
        umbral = fraccion * con_gente[len(con_gente) // 2]
        sobre_umbral = [i for i, s in enumerate(serie) if s["densidad"] >= umbral]
        inicio, fin = sobre_umbral[0], sobre_umbral[-1]
        for i, s in enumerate(serie):
            # 1 = meseta, 0 = llenado o vaciado; queda en densidad.csv para graficar
            s["estacionario"] = 1 if inicio <= i <= fin else 0
        meseta = serie[inicio : fin + 1]
        densidad = sum(s["densidad"] for s in meseta) / len(meseta)
        velocidad = sum(s["velocidad_media"] for s in meseta) / len(meseta)
        return densidad, velocidad

    @staticmethod
    def _promedio_individual(experimento: Experimento, clave: str) -> float:
        """Promedio de un indicador individual usando exp.individual o el dict del Lab 1."""
        if experimento.individual is not None and not experimento.individual.empty and clave in experimento.individual.columns:
            return float(experimento.individual[clave].mean())
        valores = [ind[clave] for ind in experimento.resultados_individuales.values() if clave in ind]
        return float(np.mean(valores)) if valores else 0.0

    def _indicadores_comparativos_lab2(
        self,
        experimento: Experimento,
        datos: pd.DataFrame,
        resolucion_grilla: float,
    ) -> dict[str, Any]:
        """Reúne las métricas del Lab 2 disponibles en el experimento para la comparación integral."""
        extras: dict[str, Any] = {}

        est = getattr(experimento, "estadistica_velocidades", None)
        if est is not None and not est.empty and "unidad_analisis" in est.columns:
            por_unidad = est.set_index("unidad_analisis")
            if "instantanea" in por_unidad.index:
                f = por_unidad.loc["instantanea"]
                extras.update({
                    "v_inst_media": float(f["media"]),
                    "v_inst_mediana": float(f["mediana"]),
                    "v_inst_std": float(f["desviacion_estandar"]),
                    "v_inst_iqr": float(f["iqr"]),
                    "v_inst_p10": float(f["p10"]),
                    "v_inst_p90": float(f["p90"]),
                    "pct_atipicos_inst": float(f["pct_atipicos"]),
                })
            if "por_peaton" in por_unidad.index:
                f = por_unidad.loc["por_peaton"]
                extras.update({
                    "v_peaton_mediana": float(f["mediana"]),
                    "v_peaton_std": float(f["desviacion_estandar"]),
                    "v_peaton_iqr": float(f["iqr"]),
                    "pct_atipicos_peaton": float(f["pct_atipicos"]),
                })

        esp = getattr(experimento, "espaciamiento", None)
        if esp is not None and not esp.empty:
            s = esp["s_mean"].to_numpy(dtype=float)
            extras.update({
                "s_mean_media": float(np.mean(s)),
                "s_mean_mediana": float(np.median(s)),
                "s_mean_std": float(np.std(s, ddof=1)) if len(s) >= 2 else float("nan"),
                "n_pares_espaciamiento": int(len(s)),
            })

        pred = getattr(experimento, "predicciones_modelado", None)
        if pred is not None and not pred.empty:
            conjuntos = sorted(set(pred["conjunto"].astype(str)))
            e_lin = pred["residuo_lineal"].to_numpy(dtype=float)
            e_wei = pred["residuo_weidmann"].to_numpy(dtype=float)
            ok_lin = np.isfinite(e_lin)
            ok_wei = np.isfinite(e_wei)
            extras.update({
                "conjunto_modelado": conjuntos[0] if len(conjuntos) == 1 else "+".join(conjuntos),
                "rmse_lineal_global": float(np.sqrt(np.mean(e_lin[ok_lin] ** 2))) if ok_lin.any() else float("nan"),
                "rmse_weidmann_global": float(np.sqrt(np.mean(e_wei[ok_wei] ** 2))) if ok_wei.any() else float("nan"),
            })

        if not datos.empty:
            grilla = calcular_grilla_ocupacion(datos, self.corredor, resolucion_grilla)
            extras.update({
                "ocupacion_celda_max_obs": int(grilla.frecuencia.max()),
                "densidad_media_celda_max": float(grilla.densidad_media.max()),
                "densidad_instantanea_pico_celda_max": float(grilla.densidad_instantanea_pico.max()),
            })

        return extras
