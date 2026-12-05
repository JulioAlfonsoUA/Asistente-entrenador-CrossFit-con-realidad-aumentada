"""
Construye la plantilla 3D de una sola repetición del JSOn de los esqueletos de 
un ejercicio concreto.
"""
from config import CONFIGURACION_PLANTILLAS, IDX, MIN_VISIBILIDAD, SUAVIZADO_S, PARES, PASO_CLAVE, GRUPOS_DTW
from dtaidistance import dtw_ndim
from scipy.signal import savgol_filter, find_peaks
from utils import json_legible
from pathlib import Path
import numpy as np
import json, sys

def main(tecnicas : list[str] = None) -> None:
    entradas = sorted(Path("jason/tecnicas").glob("*json"))
    if tecnicas:
        entradas = [entrada for entrada in entradas if entrada.stem in tecnicas]

    if not entradas:
        print("NO se encontró json")
        return

    for entrada in entradas:
        print(crear_plantilla(entrada, Path("jason/plantillas") / f"{entrada.stem}.json"))

def crear_plantilla(ruta_json : Path, ruta_salida : Path) -> str:
    with Path(ruta_json).open(encoding="utf-8") as f:
        datos = json.load(f)

    config = CONFIGURACION_PLANTILLAS.get(datos["tecnica"])
    if not config:
        return "No hay configuraciones para esta plantilla"

    ids_señal = [IDX[punto] for punto in config["señal"]]

    frontales = preparar_reps(datos, "frontal", ids_señal)
    laterales = preparar_reps(datos, "lateral", ids_señal)

    if not (frontales and laterales):
        return "Faltan las dos perspectivas (o una de ellas)"

    i, j, camino, errores = emparejar(frontales, laterales)
    tiempos, poses, fiabilidad, sentido = fusionar(frontales[i], laterales[j], camino, config["simetrico"])
    claves, recorrido = fotogramas_clave(tiempos, poses, fiabilidad)

    plantilla = {
        "tecnica" : datos["tecnica"],
        "origen": {
            "video": datos["video"],
            "rep_frontal_s": [round(float(frontales[i]["t"][0]), 2), round(float(frontales[i]["t"][-1]), 2)],
            "rep_lateral_s": [round(float(laterales[j]["t"][0]), 2), round(float(laterales[j]["t"][-1]), 2)],
            "error_dtw": round(float(errores[i, j]), 4),
            "lateral_mira_hacia": "izquierda" if sentido > 0 else "derecha",
        },
        "fotogramas" : [{
            "t" : round(float(clave["t"]), 3),
            "duracion" : round(float(clave["duracion"]), 3),
            "XYZ" : np.round(clave["pose"], 3).tolist(),
            "score" : np.round(clave["fiabilidad"], 3).tolist()
        } for clave in claves]
    }

    salida = Path(ruta_salida)
    salida.parent.mkdir(parents=True, exist_ok=True)
    salida.write_text(json_legible(plantilla), encoding="utf-8")

    def reps_txt(reps):
            return ", ".join(f"{r['t'][0]:.1f}-{r['t'][-1]:.1f}" for r in reps)
    return (
        f"NUEVA {salida} <- {ruta_json}\n"
        f"    reps frontales ({len(frontales)}): {reps_txt(frontales)} s\n"
        f"    reps laterales ({len(laterales)}): {reps_txt(laterales)} s\n"
        f"    error DTW (filas frontal, columnas lateral):\n" + "\n".join("      " + "  ".join(f"{e:.3f}" for e in fila) for fila in errores) + "\n"
        f"    elegida: frontal {i + 1} + lateral {j + 1}; lateral mira a la {plantilla['origen']['lateral_mira_hacia']}\n"
        f"    {len(poses)} pasos del camino DTW -> {len(claves)} fotogramas clave (recorrido {recorrido:.1f} torsos)\n"
    )

def preparar_reps(datos : dict, vista : str, ids_señal : list[int]) -> list[dict]:

    reps = []
    for tramo in datos["tramos"]:
        if tramo["vista"] != vista or len(tramo["frames"]) < 10: # Si no es la vista deseada o hay apenas frames
            continue

        tiempo, xy, puntuacion = limpiar(tramo)
        for i0, i1 in separar_reps(tiempo, xy, ids_señal):
            xy_normalizado = normalizar(xy[i0:i1 + 1])
            reps.append({
                "t" : tiempo[i0:i1 + 1],
                "XY" : xy_normalizado,
                "puntuacion" : puntuacion[i0:i1 + 1],
                "rasgos" : rasgos(xy_normalizado, puntuacion[i0:i1 + 1])
            })

    return reps

def limpiar(tramo : dict) -> tuple[np.ndarray, np.ndarray, np.ndarray]:

    t = np.array([frame["t"] for frame in tramo["frames"]])
    xy = np.array([frame["XY"] for frame in tramo["frames"]], dtype=np.float64)
    visibilidad = np.array([frame["score"] for frame in tramo["frames"]], dtype=np.float64)

    xy[visibilidad < MIN_VISIBILIDAD] = np.nan
    for punto in range(xy.shape[1]):
        for eje in (0, 1):
            xy[:, punto, eje] = rellenar_huecos(t, xy[:, punto, eje])
    
    return t, suavizar(t, xy), visibilidad

def rellenar_huecos(t : np.ndarray, serie : np.ndarray) -> np.ndarray:
    buenos = ~np.isnan(serie)
    if buenos.sum() < 2:
        return serie
    
    return np.interp(t, t[buenos], serie[buenos])

def suavizar(t : np.ndarray, xy : np.ndarray) -> np.ndarray:
    fps = 1 / np.median(np.diff(t))

    ventana_temporal = int(SUAVIZADO_S * fps)
    ventana_temporal = max(5, ventana_temporal if ventana_temporal % 2 else ventana_temporal + 1)

    if len(t) <= ventana_temporal: # Tramo muy corto para visualizar
        return xy 

    return savgol_filter(xy, ventana_temporal, polyorder=2, axis=0)

def separar_reps(t : np.ndarray, xy : np.ndarray, ids_señal : list[int]) -> list:
    altura = -xy[:, ids_señal, 1].mean(axis=1) # La y crece hacia abajo
    if np.isnan(altura).all():
        return []

    perc5, perc95 = np.nanpercentile(altura, [5, 95])
    rango = perc95 - perc5

    fps = 1 / np.median(np.diff(t))
    picos, _ = find_peaks(altura, prominence=0.5 * rango, distance=max(1, int(0.8 * fps)))
    bajo = perc5 + 0.5 * rango

    reps = []
    for k, pico in enumerate(picos):
        antes = picos[k-1] if k > 0 else 0
        despues = picos[k+1] if k < len(picos) - 1 else len(altura) - 1

        i0 = antes + int(np.argmin(altura[antes:pico+1]))
        i1 = pico + int(np.argmin(altura[pico:despues+1]))

        if altura[i0] <= bajo and altura[i1] <= bajo and i1 - i0 > 5:
            reps.append((i0, i1))

    return reps

def normalizar(xy : np.ndarray) -> np.ndarray:
    """
    Origen: tobillos (x) y suelo (y), fijos en toda la rep. Escala: longitud del torso (cuello - centro de cadera)
    cuando está más erguido (percentil 95), que mide lo mismo en la vista frontal y en la lateral.
    """
    tobillos = xy[:, [IDX["tobillo_izq"], IDX["tobillo_der"]]]
    origen = np.array([np.nanmedian(tobillos[..., 0]), np.nanmedian(tobillos[..., 1])])
    torso = np.linalg.norm(xy[:, IDX["cuello"]] - xy[:, IDX["centro_cadera"]], axis=-1)
    return (xy - origen) / np.nanpercentile(torso, 95)

def rasgos(xyn, score):
    """
    Alturas normalizadas que se ven igual de frente y de lado (izquierda y derecha juntas, pesadas por el score).
    """
    columnas = []
    for g in GRUPOS_DTW:
        if g in IDX:
            columnas.append(xyn[:, IDX[g], 1])
        else:
            a, b = IDX[g + "_izq"], IDX[g + "_der"]
            columnas.append(media_ponderada(xyn[:, a, 1], xyn[:, b, 1], score[:, a], score[:, b]))
    return np.ascontiguousarray(np.stack(columnas, axis=1), dtype=np.double)


def emparejar(frontales, laterales):
    """
    DTW entre cada rep frontal y cada rep lateral. Se queda con la pareja más parecida.
    Error = RMS por paso del camino (en torsos), para que no dependa de la duración.
    """
    errores = np.full((len(frontales), len(laterales)), np.inf)
    caminos = {}
    for i, f in enumerate(frontales):
        for j, l in enumerate(laterales):
            camino, distancia = dtw_ndim.warping_path(f["rasgos"], l["rasgos"], include_distance=True)
            errores[i, j] = np.sqrt(distancia ** 2 / len(camino))
            caminos[i, j] = camino
    i, j = np.unravel_index(np.argmin(errores), errores.shape)
    return int(i), int(j), caminos[i, j], errores

def alinear_frontal(frontal, lateral, camino):
    """
    Pone la vista frontal en la misma escala y origen que la lateral. Ambas ven la vertical (Y), así que se ajusta
    Y_lateral ≈ a * Y_frontal + b por mínimos cuadrados (pesado por score) sobre las parejas del camino DTW.
    """
    i, j = np.array(camino).T
    yf, yl = frontal["XY"][i, :, 1], lateral["XY"][j, :, 1]
    peso = np.minimum(frontal["puntuacion"][i], lateral["puntuacion"][j])
    peso = np.where((peso >= MIN_VISIBILIDAD) & np.isfinite(yf) & np.isfinite(yl), peso, 0).ravel()

    A = np.stack([np.nan_to_num(yf).ravel(), np.ones(yf.size)], axis=1)
    raiz = np.sqrt(peso)
    a, b = np.linalg.lstsq(A * raiz[:, None], np.nan_to_num(yl).ravel() * raiz, rcond=None)[0]

    alineada = dict(frontal)
    alineada["XY"] = frontal["XY"] * a
    alineada["XY"][..., 1] += b
    return alineada

def fusionar(frontal, lateral, camino, simetrico):
    """
    Para cada pareja (i, j) del camino DTW: X de la frontal, Z = horizontal de la lateral, Y = media de ambas pesada por score.
    Si el ejercicio es simétrico, izquierda y derecha comparten Z (el lado oculto de la lateral toma la del visible).
    """
    frontal = alinear_frontal(frontal, lateral, camino)
    sentido = sentido_lateral(lateral)
    z = sentido * lateral["XY"][..., 0]
    score_z = lateral["puntuacion"].copy()
    if simetrico:
        for a, b in PARES:
            comun = media_ponderada(z[:, a], z[:, b], score_z[:, a], score_z[:, b])
            z[:, a], z[:, b] = comun, comun
            score_z[:, a] = score_z[:, b] = np.maximum(score_z[:, a], score_z[:, b])

    tf, tl = frontal["t"] - frontal["t"][0], lateral["t"] - lateral["t"][0]
    tiempos, poses, fiabilidad = [], [], []
    for i, j in camino:
        x = frontal["XY"][i, :, 0]
        y = media_ponderada(frontal["XY"][i, :, 1], lateral["XY"][j, :, 1], frontal["puntuacion"][i], lateral["puntuacion"][j])
        tiempos.append((tf[i] + tl[j]) / 2)
        poses.append(np.stack([x, y, z[j]], axis=-1))
        fiabilidad.append(np.minimum(frontal["puntuacion"][i], score_z[j]))
    return np.array(tiempos), np.array(poses), np.array(fiabilidad), sentido

def media_ponderada(a, b, wa, wb):
    """
    Media de a y b pesada por sus scores. Si ninguno es fiable, media simple.
    """
    w = wa + wb
    return np.where(w > 0, (a * wa + b * wb) / np.where(w > 0, w, 1), (a + b) / 2)

def sentido_lateral(lateral):
    """
    +1 si en la vista lateral el atleta mira hacia la izquierda de la imagen (puntas de los pies a la izquierda de los talones), -1 si mira a la derecha.
    Convenio: el atleta mira hacia -Z, como en la vista frontal (proyectar con yaw = 90° da la vista mirando a la izquierda).
    """
    xy, score = lateral["XY"], lateral["puntuacion"]
    delante = [xy[:, IDX[f"punta_pie_{lado}"], 0] - xy[:, IDX[f"talon_{lado}"], 0] for lado in ("izq", "der")]
    pesos = [np.minimum(score[:, IDX[f"punta_pie_{lado}"]], score[:, IDX[f"talon_{lado}"]]) for lado in ("izq", "der")]
    return 1 if np.median(media_ponderada(*delante, *pesos)) < 0 else -1

def fotogramas_clave(tiempos, poses, fiabilidad, paso=PASO_CLAVE):
    """
    Resume la secuencia por cambio de postura, no por tiempo: se abre un fotograma clave nuevo cuando la postura se aleja
    más de 'paso' torsos (media de los puntos fiables) de la del inicio del fotograma clave actual. Se compara con el
    inicio y no con el frame anterior para que el ruido no se acumule: las fases quietas quedan en un solo fotograma
    (con su duración) y las rápidas en muchos. Cada fotograma clave es la media de los frames que resume.
    """
    fiable = (fiabilidad >= MIN_VISIBILIDAD).astype(float)

    def distancia(a, b):
        d = np.linalg.norm(poses[a] - poses[b], axis=-1)
        w = fiable[a] * fiable[b]
        return (d * w).sum() / w.sum() if w.sum() > 0 else d.mean()

    inicios = [0]
    for k in range(1, len(poses)):
        if distancia(k, inicios[-1]) > paso:
            inicios.append(k)

    claves = []
    for a, b in zip(inicios, inicios[1:] + [len(poses)]):
        claves.append({"t": tiempos[a], "duracion": (tiempos[b] if b < len(poses) else tiempos[-1]) - tiempos[a],
                       "pose": poses[a:b].mean(axis=0), "fiabilidad": fiabilidad[a:b].mean(axis=0)})
    recorrido = sum(distancia(a, b) for a, b in zip(inicios, inicios[1:]))
    return claves, recorrido

if __name__ == "__main__":
    main([a for a in sys.argv[1:] if not a.startswith("--")])