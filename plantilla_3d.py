"""
Construye la plantilla 3D de UNA repetición a partir del JSON de esqueletos de regenerador_tecnica.py.
Pasos: limpiar y suavizar -> separar repeticiones -> normalizar -> emparejar frontal y lateral con DTW
-> fusionar en 3D (X de la frontal, Z de la lateral, Y de ambas) -> resumir en fotogramas clave.
Uso:  python plantilla_3d.py [snatch ...]
"""
import sys
import json
from pathlib import Path
import numpy as np
from scipy.signal import savgol_filter, find_peaks
from dtaidistance import dtw_ndim
from config import NOMBRES, IDX, MIN_VISIBILIDAD
from utils import json_legible

# Puntos cuya altura marca las repeticiones y si el ejercicio es simétrico (izquierda y derecha a la misma profundidad).
CONFIG_PLANTILLAS = {
    "snatch": {"senal": ["muneca_izq", "muneca_der"], "simetrico": True},
}
CONFIG_PREDETERMINADA = {"senal": ["muneca_izq", "muneca_der"], "simetrico": True}

SUAVIZADO_S = 0.2  # ventana de Savitzky-Golay (segundos)
PASO_CLAVE = 0.05  # cambio de postura (en torsos) entre fotogramas clave: más pequeño = más fotogramas
GRUPOS_DTW = ["cuello", "centro_cadera", "hombro", "codo", "muneca", "cadera", "rodilla"]  # alturas que se comparan
PARES = [(IDX[n], IDX[n[:-4] + "_der"]) for n in NOMBRES if n.endswith("_izq")]
HUESOS = [("hombro", "codo"), ("codo", "muneca"), ("cadera", "rodilla"), ("rodilla", "tobillo")]  # para la comprobación


def media_ponderada(a, b, wa, wb):
    """
    Media de a y b pesada por sus scores. Si ninguno es fiable, media simple.
    """
    w = wa + wb
    return np.where(w > 0, (a * wa + b * wb) / np.where(w > 0, w, 1), (a + b) / 2)


def limpiar(tramo):
    """
    Pasa los frames del JSON a arrays, quita los puntos con score bajo, rellena los huecos interpolando y suaviza.
    Los scores se conservan sin tocar: los puntos rellenados siguen marcados como poco fiables.
    """
    t = np.array([f["t"] for f in tramo["frames"]])
    xy = np.array([f["xy"] for f in tramo["frames"]], dtype=np.float64)  # (F, 26, 2)
    score = np.array([f["score"] for f in tramo["frames"]], dtype=np.float64)  # (F, 26)

    xy[score < MIN_VISIBILIDAD] = np.nan
    for p in range(xy.shape[1]):
        for c in range(2):
            validos = ~np.isnan(xy[:, p, c])
            if validos.sum() >= 2:
                xy[:, p, c] = np.interp(t, t[validos], xy[validos, p, c])

    fps = 1 / np.median(np.diff(t))
    ventana = max(5, int(SUAVIZADO_S * fps) | 1)  # impar
    if len(t) > ventana:
        xy = savgol_filter(xy, ventana, 2, axis=0)
    return t, xy, score


def separar_reps(t, xy, ids_senal):
    """
    Una repetición va de un punto bajo de la señal (p. ej. barra en el suelo) al siguiente, pasando por un pico.
    Se descartan las reps cortadas por el inicio o el final del tramo (no empiezan y acaban abajo).
    """
    altura = -xy[:, ids_senal, 1].mean(axis=1)  # en la imagen la y crece hacia abajo
    if np.isnan(altura).all():
        return []

    p5, p95 = np.nanpercentile(altura, [5, 95])
    rango = p95 - p5
    fps = 1 / np.median(np.diff(t))
    picos, _ = find_peaks(altura, prominence=0.5 * rango, distance=max(1, int(0.8 * fps)))
    bajo = p5 + 0.3 * rango

    reps = []
    for k, pico in enumerate(picos):
        antes = picos[k - 1] if k > 0 else 0
        despues = picos[k + 1] if k + 1 < len(picos) else len(altura) - 1
        i0 = antes + int(np.argmin(altura[antes:pico + 1]))
        i1 = pico + int(np.argmin(altura[pico:despues + 1]))
        if altura[i0] <= bajo and altura[i1] <= bajo and i1 - i0 > 5:
            reps.append((i0, i1))
    return reps


def normalizar(xy):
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


def preparar_reps(contenido, vista, ids_senal):
    """
    Todas las repeticiones completas de los tramos de una vista, ya normalizadas.
    """
    reps = []
    for tramo in contenido["tramos"]:
        if tramo["vista"] != vista or len(tramo["frames"]) < 10:
            continue
        t, xy, score = limpiar(tramo)
        for i0, i1 in separar_reps(t, xy, ids_senal):
            xyn = normalizar(xy[i0:i1 + 1])
            reps.append({"t": t[i0:i1 + 1], "xy": xyn, "score": score[i0:i1 + 1], "rasgos": rasgos(xyn, score[i0:i1 + 1])})
    return reps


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


def sentido_lateral(lateral):
    """
    +1 si en la vista lateral el atleta mira hacia la izquierda de la imagen (puntas de los pies a la izquierda de los talones), -1 si mira a la derecha.
    Convenio: el atleta mira hacia -Z, como en la vista frontal (proyectar con yaw = 90° da la vista mirando a la izquierda).
    """
    xy, score = lateral["xy"], lateral["score"]
    delante = [xy[:, IDX[f"punta_pie_{lado}"], 0] - xy[:, IDX[f"talon_{lado}"], 0] for lado in ("izq", "der")]
    pesos = [np.minimum(score[:, IDX[f"punta_pie_{lado}"]], score[:, IDX[f"talon_{lado}"]]) for lado in ("izq", "der")]
    return 1 if np.median(media_ponderada(*delante, *pesos)) < 0 else -1


def fusionar(frontal, lateral, camino, simetrico):
    """
    Para cada pareja (i, j) del camino DTW: X de la frontal, Z = horizontal de la lateral, Y = media de ambas pesada por score.
    Si el ejercicio es simétrico, izquierda y derecha comparten Z (el lado oculto de la lateral toma la del visible).
    """
    sentido = sentido_lateral(lateral)
    z = sentido * lateral["xy"][..., 0]
    score_z = lateral["score"].copy()
    if simetrico:
        for a, b in PARES:
            comun = media_ponderada(z[:, a], z[:, b], score_z[:, a], score_z[:, b])
            z[:, a], z[:, b] = comun, comun
            score_z[:, a] = score_z[:, b] = np.maximum(score_z[:, a], score_z[:, b])

    tf, tl = frontal["t"] - frontal["t"][0], lateral["t"] - lateral["t"][0]
    tiempos, poses, fiabilidad = [], [], []
    for i, j in camino:
        x = frontal["xy"][i, :, 0]
        y = media_ponderada(frontal["xy"][i, :, 1], lateral["xy"][j, :, 1], frontal["score"][i], lateral["score"][j])
        tiempos.append((tf[i] + tl[j]) / 2)
        poses.append(np.stack([x, y, z[j]], axis=-1))
        fiabilidad.append(np.minimum(frontal["score"][i], score_z[j]))
    return np.array(tiempos), np.array(poses), np.array(fiabilidad), sentido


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


def variacion_huesos(poses):
    """
    Comprobación: en 3D las longitudes de los huesos deberían ser casi constantes. Devuelve el coeficiente de variación medio.
    """
    cvs = []
    for a, b in HUESOS:
        for lado in ("izq", "der"):
            largo = np.linalg.norm(poses[:, IDX[f"{a}_{lado}"]] - poses[:, IDX[f"{b}_{lado}"]], axis=-1)
            cvs.append(np.std(largo) / np.mean(largo))
    return float(np.mean(cvs))


def crear_plantilla(ruta_json, ruta_salida):
    with Path(ruta_json).open(encoding="utf-8") as f:
        contenido = json.load(f)
    config = CONFIG_PLANTILLAS.get(contenido["tecnica"], CONFIG_PREDETERMINADA)
    ids_senal = [IDX[p] for p in config["senal"]]

    frontales = preparar_reps(contenido, "frontal", ids_senal)
    laterales = preparar_reps(contenido, "lateral", ids_senal)
    if not frontales or not laterales:
        return f"ERROR {ruta_json}: reps frontales {len(frontales)}, laterales {len(laterales)} (hacen falta de las dos vistas)"

    i, j, camino, errores = emparejar(frontales, laterales)
    tiempos, poses, fiabilidad, sentido = fusionar(frontales[i], laterales[j], camino, config["simetrico"])
    claves, recorrido = fotogramas_clave(tiempos, poses, fiabilidad)

    plantilla = {
        "tecnica": contenido["tecnica"],
        "origen": {
            "video": contenido["video"],
            "rep_frontal_s": [round(float(frontales[i]["t"][0]), 2), round(float(frontales[i]["t"][-1]), 2)],
            "rep_lateral_s": [round(float(laterales[j]["t"][0]), 2), round(float(laterales[j]["t"][-1]), 2)],
            "error_dtw": round(float(errores[i, j]), 4),
            "lateral_mira_hacia": "izquierda" if sentido > 0 else "derecha",
        },
        "ejes": "X: horizontal de la vista frontal (positivo = izquierda del atleta), Y: vertical hacia abajo (0 = suelo), "
                "Z: profundidad (el atleta mira hacia -Z). Unidades: longitud del torso (cuello - centro de cadera).",
        "puntos": NOMBRES,
        "fotogramas": [{
            "t": round(float(c["t"]), 3),
            "duracion": round(float(c["duracion"]), 3),
            "xyz": np.round(c["pose"], 3).tolist(),
            "fiabilidad": np.round(c["fiabilidad"], 2).tolist(),
        } for c in claves],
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
        f"    variación de huesos 3D: {100 * variacion_huesos(poses):.1f} %"
    )


def main(tecnicas=None):
    entradas = sorted(Path("jason/tecnicas").glob("*.json"))
    if tecnicas:
        entradas = [e for e in entradas if e.stem in tecnicas]
    if not entradas:
        print("No hay JSON de técnicas (genera primero con regenerador_tecnica.py)")
        return
    for entrada in entradas:
        print(crear_plantilla(entrada, Path("jason/plantillas") / f"{entrada.stem}.json"))


if __name__ == "__main__":
    main([a for a in sys.argv[1:] if not a.startswith("--")])
