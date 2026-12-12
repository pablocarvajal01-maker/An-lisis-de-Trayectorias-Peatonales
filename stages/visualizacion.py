"""Etapa de visualización: genera las 8 figuras del informe dentro del pipeline.

Va entre ComparacionExperimentos y ExportacionResultados (recibe y devuelve el
ResultadoAnalisis) y guarda en <salida>/figuras/ con el formato de --formato-figuras:

  fig1_trayectorias           trayectorias de una muestra de peatones (baja, media y alta densidad)
  fig2_histograma_velocidades velocidad instantánea (tramos) y media por peatón, por experimento
  fig3_caja_velocidades       diagrama de caja por experimento, con las dos unidades de análisis
  fig4_serie_velocidad        velocidad de un peatón: original contra media móvil (k = 4, 16, 32)
  fig5_mapa_ocupacion         mapa de calor de la densidad media por celda (--resolucion-grilla)
  fig6_espaciamiento_velocidad  s̄ contra v con las curvas lineal y de Weidmann ajustadas
  fig7_residuos               residuos del conjunto de test, contra s̄ y su distribución
  fig8_flujo_densidad         flujo específico contra densidad: q = ρ·v contra J/W por cruces

Cada figura sale de lo que dejaron las etapas anteriores (exp.datos, exp.cinematica, exp.espaciamiento,
exp.predicciones_modelado, exp.serie_densidad y la comparación), sin leer archivos. Las curvas de la
figura 6 salen de la etapa de modelado, que se le pasa al construir esta.

Las figuras no son críticas: si una no tiene datos se omite y si falla se avisa por stderr y las demás
siguen, así un problema de dibujo no frena la exportación de los CSV.
"""

import sys
from pathlib import Path

import matplotlib

# backend sin ventana pa que corra tambien en el servidor linux
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.collections import LineCollection  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

from models.corredor import Corredor  # noqa: E402
from models.experimento import Experimento  # noqa: E402
from models.resultado_analisis import ResultadoAnalisis  # noqa: E402
from pipeline.contexto import ContextoPipeline  # noqa: E402
from pipeline.etapa import EtapaPipeline  # noqa: E402
from stages.espacial import calcular_grilla_ocupacion  # noqa: E402

CARPETA_FIGURAS = "figuras"
DPI = 200
GRIS = "0.65"
COLUMNAS_GRILLA = 3
# tope de puntos en el fondo de densidad de la figura 6 (hay ~1.9 millones de pares s̄-v)
MAX_PUNTOS_FONDO = 200_000
MIN_PUNTOS_POR_BIN = 50


def _codigo(nombre: str) -> str:
    """uni_corr_500_03 -> 03"""
    return nombre.rsplit("_", 1)[-1]


def _colores(experimentos: list[Experimento]) -> dict[str, tuple]:
    """un color fijo por experimento, el mismo en todas las figuras"""
    paleta = plt.get_cmap("tab10")
    return {e.nombre: paleta(i % 10) for i, e in enumerate(sorted(experimentos, key=lambda e: e.nombre))}


def _grilla(n: int, **opciones):
    """grilla de n paneles en 3 columnas; los paneles que sobran se esconden"""
    filas = -(-n // COLUMNAS_GRILLA)
    fig, ejes = plt.subplots(
        filas, COLUMNAS_GRILLA, figsize=(4.0 * COLUMNAS_GRILLA, 2.9 * filas), squeeze=False, **opciones
    )
    planos = ejes.ravel()
    for eje in planos[n:]:
        eje.set_visible(False)
    return fig, planos[:n]


def _rotular_grilla(planos, xlabel: str, ylabel: str) -> None:
    """rotulos solo en el borde de la grilla pa no repetirlos en cada panel"""
    for i, eje in enumerate(planos):
        if i % COLUMNAS_GRILLA == 0:
            eje.set_ylabel(ylabel)
        if i + COLUMNAS_GRILLA >= len(planos):
            eje.set_xlabel(xlabel)


def _leyenda(eje, **opciones) -> None:
    """leyenda solo si hay algo etiquetado (con pocos datos puede no quedar ningun bin)"""
    handles, _ = eje.get_legend_handles_labels()
    if handles:
        eje.legend(**opciones)


def _guardar(fig, ruta: Path, ajustar: bool = True, rect: tuple[float, float, float, float] | None = None) -> None:
    if ajustar:
        fig.tight_layout(rect=rect) if rect is not None else fig.tight_layout()
    fig.savefig(ruta, dpi=DPI, bbox_inches="tight")
    plt.close(fig)


def _medias_por_bin(s: np.ndarray, y: np.ndarray, bordes: np.ndarray, minimo: int = MIN_PUNTOS_POR_BIN):
    """media y desviacion de y en cada bin de s; solo bins con al menos `minimo` puntos"""
    n_bins = len(bordes) - 1
    idx = np.digitize(s, bordes) - 1
    dentro = (idx >= 0) & (idx < n_bins)
    idx, yy = idx[dentro], y[dentro]
    n = np.bincount(idx, minlength=n_bins)
    suma = np.bincount(idx, weights=yy, minlength=n_bins)
    suma2 = np.bincount(idx, weights=yy * yy, minlength=n_bins)
    ok = n >= minimo
    media = suma[ok] / n[ok]
    desv = np.sqrt(np.maximum(suma2[ok] / n[ok] - media**2, 0.0))
    centros = (bordes[:-1] + bordes[1:]) / 2.0
    return centros[ok], media, desv


def _estadisticos_caja(v: np.ndarray, max_atipicos: int = 300) -> dict:
    """cuartiles, bigotes a 1.5·IQR (como estadistica_velocidades.csv) y una muestra de atipicos"""
    q1, mediana, q3 = np.percentile(v, [25, 50, 75])
    iqr = q3 - q1
    inf, sup = q1 - 1.5 * iqr, q3 + 1.5 * iqr
    atipicos = v[(v < inf) | (v > sup)]
    if len(atipicos) > max_atipicos:
        atipicos = np.random.default_rng(0).choice(atipicos, max_atipicos, replace=False)
    return {
        "med": float(mediana), "q1": float(q1), "q3": float(q3),
        "whislo": float(v[v >= inf].min()), "whishi": float(v[v <= sup].max()),
        "fliers": atipicos,
    }


class Visualizacion(EtapaPipeline[ResultadoAnalisis, ResultadoAnalisis]):
    """Genera las figuras del informe a partir de los resultados en memoria."""

    def __init__(
        self,
        modelado=None,
        experimentos_trayectorias: tuple[str, ...] = ("01", "05", "09"),
        experimentos_serie: tuple[str, ...] = ("02", "05"),
        muestra_trayectorias: int = 30,
        corredor: Corredor | None = None,
    ) -> None:
        # la etapa de modelado ya ejecutada trae los ajustes (curvas de la figura 6)
        self.modelado = modelado
        self.experimentos_trayectorias = experimentos_trayectorias
        self.experimentos_serie = experimentos_serie
        self.muestra_trayectorias = muestra_trayectorias
        self.corredor = corredor or Corredor()
        self.guardadas: list[str] = []
        self.omitidas: list[str] = []
        self.fallidas: list[str] = []

    def ejecutar(self, resultado: ResultadoAnalisis, contexto: ContextoPipeline) -> ResultadoAnalisis:
        self.guardadas, self.omitidas, self.fallidas = [], [], []
        if contexto.ruta_salida is None:
            print("  Visualización: sin carpeta de salida, no se guardan figuras")
            return resultado
        carpeta = Path(contexto.ruta_salida) / CARPETA_FIGURAS
        carpeta.mkdir(parents=True, exist_ok=True)
        extension = contexto.formato_figuras
        exps = sorted(resultado.experimentos, key=lambda e: e.nombre)
        colores = _colores(exps)

        figuras = [
            ("fig1_trayectorias", self._fig_trayectorias),
            ("fig2_histograma_velocidades", self._fig_histograma),
            ("fig3_caja_velocidades", self._fig_caja),
            ("fig4_serie_velocidad", self._fig_serie_velocidad),
            ("fig5_mapa_ocupacion", self._fig_mapa_ocupacion),
            ("fig6_espaciamiento_velocidad", self._fig_espaciamiento_velocidad),
            ("fig7_residuos", self._fig_residuos),
            ("fig8_flujo_densidad", self._fig_flujo_densidad),
        ]
        for nombre, funcion in figuras:
            ruta = carpeta / f"{nombre}.{extension}"
            try:
                hecha = funcion(exps, colores, resultado, contexto, ruta)
            except Exception as error:  # una figura que falla no tiene que frenar la exportacion
                plt.close("all")
                self.fallidas.append(nombre)
                print(f"  Visualización: {nombre} falló ({type(error).__name__}: {error})", file=sys.stderr)
                continue
            (self.guardadas if hecha else self.omitidas).append(nombre)

        resumen = f"  Visualización: {len(self.guardadas)} figuras guardadas en {carpeta}"
        if self.omitidas:
            resumen += f" | sin datos: {', '.join(self.omitidas)}"
        if self.fallidas:
            resumen += f" | con error: {', '.join(self.fallidas)}"
        print(resumen)
        return resultado

    def _elegir(self, exps: list[Experimento], codigos: tuple[str, ...]) -> list[Experimento]:
        """experimentos por codigo (01, 05...); si ninguno existe, los primeros"""
        por_codigo = {_codigo(e.nombre): e for e in exps}
        elegidos = [por_codigo[c] for c in dict.fromkeys(codigos) if c in por_codigo]
        return elegidos if elegidos else exps[: len(codigos)]

    # 1. trayectorias

    def _fig_trayectorias(self, exps, colores, resultado, contexto, ruta) -> bool:
        elegidos = [e for e in self._elegir(exps, self.experimentos_trayectorias) if not e.datos.empty]
        if not elegidos:
            return False
        c = self.corredor
        muestras = []
        for exp in elegidos:
            ids = np.unique(exp.datos["id_peaton"].to_numpy())
            paso = max(1, len(ids) // self.muestra_trayectorias)
            elegidos_ids = ids[::paso][: self.muestra_trayectorias]
            sub = exp.datos[exp.datos["id_peaton"].isin(elegidos_ids)]
            segmentos = [g[["x", "y"]].to_numpy() for _, g in sub.groupby("id_peaton", sort=False)]
            muestras.append((exp, len(ids), len(elegidos_ids), segmentos))
        y_bajo = min(float(s[:, 1].min()) for *_, segs in muestras for s in segs) - 0.5
        y_alto = max(float(s[:, 1].max()) for *_, segs in muestras for s in segs) + 0.5

        fig, ejes = plt.subplots(1, len(muestras), figsize=(3.4 * len(muestras) + 0.8, 7.2), squeeze=False)
        for eje, (exp, total, mostrados, segmentos) in zip(ejes[0], muestras):
            eje.add_collection(LineCollection(segmentos, colors=[colores[exp.nombre]], linewidths=0.8, alpha=0.7))
            for pared in (c.x_min, c.x_max):
                eje.axvline(pared, color="black", lw=2)
            for y in (c.y_medicion_min, c.y_medicion_max):
                eje.axhline(y, color="0.5", ls=":", lw=0.9)
            eje.axhline(c.y_linea_flujo, color="0.3", ls="--", lw=0.9)
            eje.set_xlim(c.x_min - 1.0, c.x_max + 1.0)
            eje.set_ylim(y_bajo, y_alto)
            eje.set_aspect("equal")
            eje.set_title(f"Exp. {_codigo(exp.nombre)}\n{mostrados} de {total} peatones", fontsize=10)
            eje.set_xlabel("x [m]")
        ejes[0][0].set_ylabel("y [m]")
        ejes[0][0].legend(
            handles=[
                Line2D([], [], color="black", lw=2, label="paredes"),
                Line2D([], [], color="0.5", ls=":", label="área de medición"),
                Line2D([], [], color="0.3", ls="--", label="línea de flujo"),
            ],
            fontsize=7, loc="lower left", framealpha=0.9,
        )
        fig.suptitle("Trayectorias espaciales de peatones en el corredor", fontsize=11)
        _guardar(fig, ruta, rect=(0, 0, 1, 0.96))
        return True

    # 2. histograma

    def _fig_histograma(self, exps, colores, resultado, contexto, ruta) -> bool:
        con_datos = [e for e in exps if e.cinematica is not None and not e.cinematica.empty]
        if not con_datos:
            return False
        bordes = np.linspace(0.0, 3.0, 61)
        fig, planos = _grilla(len(con_datos), sharex=True)
        for eje, exp in zip(planos, con_datos):
            v = exp.cinematica["v"].to_numpy(dtype=float)
            v = v[np.isfinite(v)]
            eje.hist(v, bins=bordes, density=True, color=colores[exp.nombre], alpha=0.65,
                     label="instantánea (por tramo)")
            if exp.cinematica_peaton is not None and not exp.cinematica_peaton.empty:
                vp = exp.cinematica_peaton["velocidad_media"].to_numpy(dtype=float)
                eje.hist(vp[np.isfinite(vp)], bins=bordes, density=True, histtype="step", color="black",
                         lw=1.2, label="media por peatón")
            eje.set_title(f"Exp. {_codigo(exp.nombre)}", fontsize=10)
            eje.grid(alpha=0.3)
        planos[0].legend(fontsize=7, loc="upper right")
        _rotular_grilla(planos, "Velocidad [m/s]", "Densidad de probabilidad [s/m]")
        fig.suptitle("Histograma de velocidades por experimento (instantánea vs. media por peatón)", fontsize=11)
        _guardar(fig, ruta, rect=(0, 0, 1, 0.96))
        return True

    # 3. caja

    def _fig_caja(self, exps, colores, resultado, contexto, ruta) -> bool:
        con_datos = [e for e in exps if e.cinematica is not None and not e.cinematica.empty]
        if not con_datos:
            return False
        fig, eje = plt.subplots(figsize=(1.0 * len(con_datos) + 3.5, 4.8))
        ancho = 0.34
        for i, exp in enumerate(con_datos):
            color = colores[exp.nombre]
            v = exp.cinematica["v"].to_numpy(dtype=float)
            v = v[np.isfinite(v)]
            series = [(i - 0.2, v, color, color)]
            if exp.cinematica_peaton is not None and not exp.cinematica_peaton.empty:
                vp = exp.cinematica_peaton["velocidad_media"].to_numpy(dtype=float)
                vp = vp[np.isfinite(vp)]
                if len(vp):
                    series.append((i + 0.2, vp, "white", color))
            for posicion, valores, relleno, borde in series:
                if len(valores) == 0:
                    continue
                eje.bxp(
                    [_estadisticos_caja(valores)], positions=[posicion], widths=ancho, patch_artist=True,
                    boxprops=dict(facecolor=relleno, edgecolor=borde, alpha=0.85),
                    medianprops=dict(color="black", lw=1.4),
                    whiskerprops=dict(color=borde), capprops=dict(color=borde),
                    flierprops=dict(marker=".", markersize=2, markeredgecolor=borde, alpha=0.4),
                )
        eje.set_xticks(range(len(con_datos)))
        eje.set_xticklabels([_codigo(e.nombre) for e in con_datos])
        eje.set_xlabel("Experimento")
        eje.set_ylabel("Velocidad [m/s]")
        eje.set_ylim(bottom=0)
        eje.grid(axis="y", alpha=0.3)
        eje.legend(
            handles=[
                Patch(facecolor="0.55", edgecolor="0.3", label="instantánea (por tramo)"),
                Patch(facecolor="white", edgecolor="0.3", label="media por peatón"),
            ],
            fontsize=8, loc="upper right",
        )
        eje.set_title("Distribución de velocidades por experimento (bigotes a 1,5·IQR; muestra de atípicos)", fontsize=10)
        _guardar(fig, ruta)
        return True

    # 4. serie temporal

    def _fig_serie_velocidad(self, exps, colores, resultado, contexto, ruta) -> bool:
        elegidos = [e for e in self._elegir(exps, self.experimentos_serie)
                    if e.cinematica is not None and not e.cinematica.empty
                    and e.cinematica_peaton is not None and not e.cinematica_peaton.empty]
        if not elegidos:
            return False
        fig, ejes = plt.subplots(1, len(elegidos), figsize=(6.0 * len(elegidos), 4.4), squeeze=False)
        paleta = plt.get_cmap("tab10")
        for eje, exp in zip(ejes[0], elegidos):
            fps = exp.fps_efectivo(contexto.fps)
            cp = exp.cinematica_peaton
            # el peaton con un numero de tramos tipico (el mas cercano a la mediana)
            n = cp["n_tramos"].to_numpy(dtype=float)
            id_peaton = cp["id_peaton"].to_numpy()[int(np.argmin(np.abs(n - np.median(n))))]
            tramos = exp.cinematica[exp.cinematica["id_peaton"] == id_peaton]
            t = tramos["t_v"].to_numpy(dtype=float)
            eje.plot(t, tramos["v"].to_numpy(dtype=float), color=GRIS, lw=0.9, label="original (por tramo)")
            ventanas = sorted(int(col.split("_k")[-1]) for col in tramos.columns if col.startswith("v_suav_k"))
            for j, k in enumerate(ventanas):
                eje.plot(t, tramos[f"v_suav_k{k}"].to_numpy(dtype=float), color=paleta(j), lw=1.6,
                         label=f"media móvil k = {k} ({k / fps:.2f} s)")
            eje.set_title(f"Exp. {_codigo(exp.nombre)} ({fps:g} fps), peatón {id_peaton}", fontsize=10)
            eje.set_xlabel("Tiempo [s]")
            eje.set_ylabel("Velocidad [m/s]")
            eje.set_ylim(bottom=0)
            eje.grid(alpha=0.3)
            eje.legend(fontsize=7, loc="upper right")
        fig.suptitle("Serie temporal de rapidez: señal original vs. suavizado por media móvil", fontsize=11)
        _guardar(fig, ruta, rect=(0, 0, 1, 0.94))
        return True

    # 5. mapa de ocupacion (frecuencia acumulada vs. densidad instantanea pico)

    def _fig_mapa_ocupacion(self, exps, colores, resultado, contexto, ruta) -> bool:
        elegidos = [e for e in self._elegir(exps, self.experimentos_trayectorias) if not e.datos.empty]
        if not elegidos:
            return False
        c = self.corredor
        res = float(contexto.resolucion_grilla)
        grillas = [calcular_grilla_ocupacion(exp.datos, c, res) for exp in elegidos]

        vmax_frec = max(float(g.frecuencia.max()) for g in grillas)
        vmax_inst = max(float(g.densidad_instantanea_pico.max()) for g in grillas)

        fig, ejes = plt.subplots(2, len(grillas), figsize=(3.4 * len(grillas) + 1.4, 11.2), squeeze=False)
        img_frec = None
        img_inst = None
        for col_idx, (exp, g) in enumerate(zip(elegidos, grillas)):
            # Fila 0: frecuencia acumulada de observaciones [obs/celda]
            eje_f = ejes[0][col_idx]
            img_frec = eje_f.pcolormesh(g.x_bordes, g.y_bordes, g.frecuencia.T, cmap="viridis", vmin=0, vmax=vmax_frec)
            eje_f.set_title(f"Exp. {_codigo(exp.nombre)} — Frecuencia acumulada\n({g.n_frames} frames)", fontsize=9)

            # Fila 1: densidad instantánea en el frame de máxima ocupación [p/m²]
            eje_i = ejes[1][col_idx]
            img_inst = eje_i.pcolormesh(
                g.x_bordes, g.y_bordes, g.densidad_instantanea_pico.T, cmap="magma", vmin=0, vmax=vmax_inst
            )
            eje_i.set_title(
                f"Exp. {_codigo(exp.nombre)} — Dens. instantánea pico\n(frame {g.frame_pico}, n={g.n_peatones_pico})",
                fontsize=9,
            )

            for eje in (eje_f, eje_i):
                for pared in (c.x_min, c.x_max):
                    eje.axvline(pared, color="white", lw=1.4)
                for y in (c.y_medicion_min, c.y_medicion_max):
                    eje.axhline(y, color="white", ls=":", lw=0.8)
                eje.set_aspect("equal")
            eje_i.set_xlabel("x [m]")

        ejes[0][0].set_ylabel("y [m]")
        ejes[1][0].set_ylabel("y [m]")
        fig.colorbar(img_frec, ax=list(ejes[0]), label=f"Frecuencia acumulada [obs/celda] (celda {res:g} m)",
                     shrink=0.82, pad=0.03)
        fig.colorbar(img_inst, ax=list(ejes[1]), label=f"Densidad instantánea pico [p/m²] (celda {res:g} m)",
                     shrink=0.82, pad=0.03)
        fig.suptitle(
            f"Mapa de calor espacial (celdas de {res:g} m): frecuencia acumulada vs. densidad instantánea pico",
            fontsize=11, y=0.99,
        )
        _guardar(fig, ruta, ajustar=False)
        return True

    # 6. espaciamiento contra velocidad

    def _predicciones(self, exps: list[Experimento]) -> pd.DataFrame | None:
        partes = [e.predicciones_modelado for e in exps
                  if e.predicciones_modelado is not None and not e.predicciones_modelado.empty]
        return pd.concat(partes, ignore_index=True) if partes else None

    def _fig_espaciamiento_velocidad(self, exps, colores, resultado, contexto, ruta) -> bool:
        pred = self._predicciones(exps)
        if pred is None:
            return False
        s = pred["s_mean"].to_numpy(dtype=float)
        v = pred["v_observada"].to_numpy(dtype=float)
        ok = np.isfinite(s) & np.isfinite(v)
        pred, s, v = pred[ok], s[ok], v[ok]
        if len(s) == 0:
            return False
        s_max = float(np.quantile(s, 0.999))
        v_max = float(np.quantile(v, 0.995)) * 1.1

        fig, eje = plt.subplots(figsize=(7.2, 5.0))
        # fondo: densidad de puntos de una muestra (hay ~1.9 millones de pares)
        if len(s) > MAX_PUNTOS_FONDO:
            idx = np.random.default_rng(0).choice(len(s), MAX_PUNTOS_FONDO, replace=False)
        else:
            idx = np.arange(len(s))
        eje.hexbin(s[idx], v[idx], gridsize=70, extent=(0, s_max, 0, v_max), bins="log", mincnt=1,
                   cmap="Greys", alpha=0.55, linewidths=0)

        bordes = np.arange(0.3, s_max + 0.1, 0.1)
        estilos = {
            "train": ("ajuste (train)", "tab:blue", "o"),
            "test": ("test", "tab:orange", "s"),
            "aparte": ("aparte", "tab:red", "^"),
        }
        if self.modelado is not None and self.modelado.experimentos_aparte:
            codigos = ", ".join(_codigo(n) for n in self.modelado.experimentos_aparte)
            estilos["aparte"] = (f"aparte (exp. {codigos})", "tab:red", "^")
        for conjunto, (etiqueta, color, marca) in estilos.items():
            sel = (pred["conjunto"] == conjunto).to_numpy()
            if not sel.any():
                continue
            centros, media, desv = _medias_por_bin(s[sel], v[sel], bordes)
            if len(centros):
                eje.errorbar(centros, media, yerr=desv, fmt=marca, color=color, ms=4, lw=0.8, capsize=0,
                             alpha=0.9, label=f"media por bin, {etiqueta}")

        ajustes = self.modelado.ajustes_globales if self.modelado is not None else {}
        s_curva = np.linspace(0.3, s_max, 200)
        lineal, weidmann = ajustes.get("lineal"), ajustes.get("weidmann")
        if lineal is not None and lineal.convergio:
            a, b = lineal.parametros
            eje.plot(s_curva, lineal.predecir(s_curva), "k--", lw=1.6, label=f"lineal: v = {a:.2f} + {b:.2f}·s̄")
        if weidmann is not None and weidmann.convergio:
            v0, T, ell = weidmann.parametros
            eje.plot(s_curva, weidmann.predecir(s_curva), color="crimson", lw=2.0,
                     label=f"Weidmann: v₀ = {v0:.2f} m/s, T = {T:.2f} s, ℓ = {ell:.2f} m")
        estrategia = getattr(self.modelado, "estrategia_efectiva", "")
        titulo_fig6 = (
            f"Espaciamiento medio vs. velocidad y ajustes (validación: {estrategia})"
            if estrategia
            else "Espaciamiento medio frente a velocidad"
        )
        eje.set_title(titulo_fig6, fontsize=10)
        eje.set_xlabel("Espaciamiento medio a los K vecinos, s̄ [m]")
        eje.set_ylabel("Velocidad instantánea, v [m/s]")
        eje.set_xlim(0, s_max)
        eje.set_ylim(0, v_max)
        eje.grid(alpha=0.3)
        _leyenda(eje, fontsize=7, loc="lower right")
        _guardar(fig, ruta)
        return True

    # 7. residuos

    def _fig_residuos(self, exps, colores, resultado, contexto, ruta) -> bool:
        pred = self._predicciones(exps)
        if pred is None:
            return False
        conjunto = "test" if (pred["conjunto"] == "test").any() else None
        sub = pred[pred["conjunto"] == "test"] if conjunto else pred
        s = sub["s_mean"].to_numpy(dtype=float)
        modelos = [("lineal", "residuo_lineal", "tab:blue", "--"), ("Weidmann", "residuo_weidmann", "crimson", "-")]
        bordes = np.arange(0.3, float(np.quantile(s, 0.999)) + 0.1, 0.1)

        fig, (izq, der) = plt.subplots(1, 2, figsize=(11.0, 4.4))
        izq.axhline(0.0, color="black", lw=0.8)
        for nombre, columna, color, estilo in modelos:
            e = sub[columna].to_numpy(dtype=float)
            ok = np.isfinite(e) & np.isfinite(s)
            if not ok.any():
                continue
            centros, media, desv = _medias_por_bin(s[ok], e[ok], bordes)
            izq.plot(centros, media, estilo, color=color, lw=1.8, label=f"{nombre}: media por bin")
            izq.fill_between(centros, media - desv, media + desv, color=color, alpha=0.12)
            der.hist(e[ok], bins=np.linspace(-1.5, 1.5, 91), density=True, histtype="step", color=color,
                     lw=1.6, ls=estilo, label=f"{nombre} (media {e[ok].mean():+.3f} m/s)")
        etiqueta = "test" if conjunto else "todos los datos"
        izq.set_title(f"Residuos contra espaciamiento ({etiqueta}; banda = ±1 desv.)", fontsize=10)
        izq.set_xlabel("Espaciamiento medio, s̄ [m]")
        izq.set_ylabel("Residuo e = v − v̂ [m/s]")
        _leyenda(izq, fontsize=8)
        izq.grid(alpha=0.3)
        der.axvline(0.0, color="black", lw=0.8)
        der.set_title(f"Distribución de los residuos ({etiqueta})", fontsize=10)
        der.set_xlabel("Residuo e = v − v̂ [m/s]")
        der.set_ylabel("Densidad de probabilidad [s/m]")
        _leyenda(der, fontsize=8)
        der.grid(alpha=0.3)
        _guardar(fig, ruta)
        return True

    # 8. flujo contra densidad

    def _fig_flujo_densidad(self, exps, colores, resultado, contexto, ruta) -> bool:
        comparacion = resultado.comparacion
        fig, eje = plt.subplots(figsize=(7.0, 5.0))
        hay_datos = False
        for exp in exps:
            serie = getattr(exp, "serie_densidad", None)
            if serie is None or serie.empty or "estacionario" not in serie.columns:
                continue
            meseta = serie[(serie["estacionario"] == 1) & (serie["densidad"] > 0)]
            eje.scatter(meseta["densidad"], meseta["flujo_especifico_rho_v"], s=6, color=colores[exp.nombre],
                        alpha=0.25)
            hay_datos = hay_datos or not meseta.empty

        mas_detenido = None
        for exp in exps:
            c = comparacion.get(exp.nombre)
            if not c:
                continue
            rho, q, j = (c["densidad_estacionaria"], c["flujo_especifico_rho_v_estacionario"],
                         c["flujo_especifico_cruces_estacionario"])
            color = colores[exp.nombre]
            eje.plot([rho, rho], [q, j], color="0.6", lw=0.8, zorder=2)
            eje.scatter(rho, q, marker="o", s=70, color=color, edgecolor="black", zorder=3)
            eje.scatter(rho, j, marker="D", s=46, color=color, edgecolor="black", zorder=3)
            eje.annotate(_codigo(exp.nombre), (rho, max(q, j)), textcoords="offset points", xytext=(5, 6),
                         fontsize=8)
            hay_datos = True
            pct = c.get("pct_tiempo_detenido_medio", 0.0)
            if mas_detenido is None or pct > mas_detenido[1]:
                mas_detenido = (exp, pct, rho, q)
        if not hay_datos:
            plt.close(fig)
            return False

        # el experimento con mas tiempo detenido es el caso congestionado
        if mas_detenido is not None and mas_detenido[1] >= 5.0:
            exp, pct, rho, q = mas_detenido
            eje.annotate(f"Exp. {_codigo(exp.nombre)}: congestionado\n({pct:.1f} % del tiempo detenido)",
                         (rho, q), textcoords="offset points", xytext=(-14, 0), fontsize=8, ha="right", va="center")
        eje.legend(
            handles=[
                Line2D([], [], marker="o", ls="", color="white", markeredgecolor="black", ms=8,
                       label="q = ρ·v medio de la meseta"),
                Line2D([], [], marker="D", ls="", color="white", markeredgecolor="black", ms=7,
                       label="J/W por cruces, misma meseta"),
                Line2D([], [], marker="o", ls="", color=GRIS, ms=4, label="ρ·v de cada segundo (meseta)"),
            ],
            fontsize=8, loc="upper left",
        )
        eje.set_title("Comparación de flujo específico y densidad en estado estacionario (q = ρ·v vs. J/W)", fontsize=10)
        eje.set_xlabel("Densidad [p/m²]")
        eje.set_ylabel("Flujo específico [p/(m·s)]")
        eje.set_xlim(left=0)
        eje.set_ylim(bottom=0)
        eje.grid(alpha=0.3)
        _guardar(fig, ruta)
        return True