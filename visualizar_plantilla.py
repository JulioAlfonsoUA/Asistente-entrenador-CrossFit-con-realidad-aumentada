"""
Muestra la plantilla 3D sobre el vídeo de referencia para comprobarla a ojo.
Modos:
  superpuesto  vídeo con el esqueleto de RTMPose (azul claro) y la plantilla proyectada encima (naranja)
  separado     vídeo con RTMPose a la izquierda y, a la derecha, la plantilla sola en la misma posición y tamaño
  giratorio    solo la plantilla, a su ritmo, con la cámara dando la vuelta alrededor (no necesita vídeo)
Uso:  python visualizar_plantilla.py snatch [--modo=superpuesto|separado|giratorio] [--mostrar]
Necesita videos/<t>.mp4, jason/tecnicas/<t>.json (regenerador_tecnica.py) y jason/plantillas/<t>.json (plantilla_3d.py).
Guarda el resultado en revision/<t>_plantilla_<modo>.mp4.
"""
import sys
import json
from pathlib import Path
import cv2
import numpy as np
from dtaidistance import dtw_ndim
from config import IDX, MIN_VISIBILIDAD, COLOR_PUNTO_PREDETERMINADO, COLOR_TEXTO
from utils import rotacion_proyeccionXY
from plantilla3d import limpiar, separar_reps, normalizar, CONFIG_PLANTILLAS, CONFIG_PREDETERMINADA
from tracker_pose import CONEXIONES, ID_HALPE26, OCULTAR, escribir

EXTENSIONES = (".mp4", ".mov", ".avi", ".mkv", ".webm")
COLOR_PLANTILLA = (0, 140, 255)  # naranja (BGR)
VIRTUALES = {ID_HALPE26[n] for n in OCULTAR}  # cabeza, cuello y centro de cadera: no se dibujan
PUNTOS_DTW = [IDX[n] for n in ("cuello", "centro_cadera", "hombro_izq", "hombro_der", "codo_izq", "codo_der", "muneca_izq",
                               "muneca_der", "cadera_izq", "cadera_der", "rodilla_izq", "rodilla_der", "tobillo_izq", "tobillo_der")]
YAW_NOMINAL = {"frontal": 0, "lateral": None}  # lateral: 270 si mira a la derecha, 90 si mira a la izquierda (se busca)


def proyectar(xyz, yaw, pitch):
    """
    Proyección ortográfica de la plantilla vista desde (yaw, pitch). Mismo convenio que la plantilla:
    yaw 0 = de frente, yaw 270 = de lado mirando a la derecha de la imagen, yaw 90 = mirando a la izquierda.
    Acepta (26, 3) o (K, 26, 3).
    """
    return rotacion_proyeccionXY(xyz, yaw, pitch)


def procrustes_2d(origen, destino, pesos):
    """
    Escala, giro y traslación que mejor llevan 'origen' sobre 'destino' (Umeyama ponderado, sin reflejos).
    Devuelve los puntos de 'origen' transformados y el error RMS ponderado en unidades de 'origen'.
    """
    w = pesos / pesos.sum()
    mo, md = w @ origen, w @ destino
    o, d = origen - mo, destino - md
    cov = (d * w[:, None]).T @ o
    U, S, Vt = np.linalg.svd(cov)
    signo = np.sign(np.linalg.det(U @ Vt)) or 1.0
    D = np.diag([1.0, signo])
    R = U @ D @ Vt
    escala = np.trace(np.diag(S) @ D) / (w @ (o ** 2).sum(1))
    transformado = escala * o @ R.T + md
    error = np.sqrt(w @ ((transformado - destino) ** 2).sum(1)) / escala
    return transformado, error


def rasgos_2d(xy2):
    """
    Posiciones normalizadas (como en plantilla_3d.normalizar) de los puntos principales, aplanadas para el DTW.
    """
    return np.ascontiguousarray(normalizar(xy2)[:, PUNTOS_DTW].reshape(len(xy2), -1), dtype=np.double)


def alinear_rep(xy_rep, plantilla_xyz, yaws, pitches):
    """
    Busca la vista (yaw, pitch) y la correspondencia frame -> fotograma clave con menor distancia DTW.
    Devuelve (yaw, pitch, clave_por_frame).
    """
    observado = rasgos_2d(xy_rep)
    mejor = None
    for yaw in yaws:
        for pitch in pitches:
            distancia = dtw_ndim.distance(observado, rasgos_2d(proyectar(plantilla_xyz, yaw, pitch)), use_c=True)
            if mejor is None or distancia < mejor[0]:
                mejor = (distancia, yaw, pitch)
    _, yaw, pitch = mejor
    camino = dtw_ndim.warping_path(observado, rasgos_2d(proyectar(plantilla_xyz, yaw, pitch)), use_c=True)
    claves = [[] for _ in range(len(observado))]
    for i, k in camino:
        claves[i].append(k)
    return yaw, pitch, [int(np.median(c)) for c in claves]


def preparar_alineacion(tecnica, plantilla):
    """
    Para cada frame del JSON de técnica que cae dentro de una repetición: fotograma clave y vista de la plantilla.
    Devuelve {t: (clave, yaw, pitch, n_rep)} y un resumen por repetición.
    """
    config = CONFIG_PLANTILLAS.get(tecnica["tecnica"], CONFIG_PREDETERMINADA)
    ids_senal = [IDX[p] for p in config["senal"]]
    plantilla_xyz = np.array([f["xyz"] for f in plantilla["fotogramas"]])

    alineacion, resumen, n_rep = {}, [], 0
    for tramo in tecnica["tramos"]:
        if len(tramo["frames"]) < 10:
            continue
        t, xy, _ = limpiar(tramo)
        nominal = YAW_NOMINAL.get(tramo["vista"])
        for i0, i1 in separar_reps(t, xy, ids_senal):
            n_rep += 1
            # Búsqueda gruesa (todas las vistas si no se conoce) y luego fina alrededor de la mejor
            gruesos = range(0, 360, 15) if nominal is None else range(nominal - 30, nominal + 31, 15)
            yaw, pitch, _ = alinear_rep(xy[i0:i1 + 1], plantilla_xyz, gruesos, (-10, 0, 10))
            yaw, pitch, claves = alinear_rep(xy[i0:i1 + 1], plantilla_xyz, range(yaw - 10, yaw + 11, 5), range(pitch - 5, pitch + 6, 5))
            for k, ti in enumerate(t[i0:i1 + 1]):
                alineacion[round(float(ti), 3)] = (claves[k], yaw % 360, pitch, n_rep)
            resumen.append(f"    rep {n_rep} ({tramo['vista']}, {t[i0]:.1f}-{t[i1]:.1f} s): yaw {yaw % 360}°, pitch {pitch}°")
    return alineacion, resumen


def dibujar_esqueleto(imagen, puntos, color, grosor, visibles=None):
    """
    Dibuja huesos y puntos (sin los puntos virtuales de Halpe26). 'visibles' = máscara de puntos fiables.
    """
    visibles = np.ones(len(puntos), bool) if visibles is None else visibles
    p = [(int(round(x)), int(round(y))) for x, y in puntos]
    for a, b in CONEXIONES:
        if visibles[a] and visibles[b]:
            cv2.line(imagen, p[a], p[b], color, grosor, cv2.LINE_AA)
    for i, punto in enumerate(p):
        if visibles[i] and i not in VIRTUALES:
            cv2.circle(imagen, punto, grosor + 2, color, -1, cv2.LINE_AA)


def frames_por_tiempo(tecnica):
    """
    Índice de los frames del JSON de técnica por su tiempo, para emparejarlos con los del vídeo.
    """
    tiempos, frames = [], []
    for tramo in tecnica["tramos"]:
        for f in tramo["frames"]:
            tiempos.append(f["t"])
            frames.append(f)
    orden = np.argsort(tiempos)
    return np.array(tiempos)[orden], [frames[i] for i in orden]


def buscar(tiempos, valor, tolerancia=0.02):
    """
    Índice del tiempo más cercano a 'valor' si está a menos de 'tolerancia' segundos; si no, None.
    """
    if len(tiempos) == 0:
        return None
    i = int(np.clip(np.searchsorted(tiempos, valor), 1, len(tiempos) - 1))
    i = i - 1 if abs(tiempos[i - 1] - valor) <= abs(tiempos[i] - valor) else i
    return i if abs(tiempos[i] - valor) <= tolerancia else None


def visualizar_video(ruta_video, tecnica, plantilla, modo, ruta_salida, mostrar=False):
    plantilla_xyz = np.array([f["xyz"] for f in plantilla["fotogramas"]])
    alineacion, resumen = preparar_alineacion(tecnica, plantilla)
    tiempos_json, frames_json = frames_por_tiempo(tecnica)
    tiempos_alineados = np.array(sorted(alineacion))

    captura = cv2.VideoCapture(str(ruta_video))
    if not captura.isOpened():
        raise ValueError(f"No se puede abrir el vídeo {ruta_video}")
    fps = captura.get(cv2.CAP_PROP_FPS) or 30
    ancho, alto = int(captura.get(cv2.CAP_PROP_FRAME_WIDTH)), int(captura.get(cv2.CAP_PROP_FRAME_HEIGHT))
    tamano = (2 * ancho, alto) if modo == "separado" else (ancho, alto)
    Path(ruta_salida).parent.mkdir(parents=True, exist_ok=True)
    escritor = cv2.VideoWriter(str(ruta_salida), cv2.VideoWriter_fourcc(*"mp4v"), fps, tamano)

    errores = []
    try:
        while True:
            ok, frame = captura.read()
            if not ok:
                break
            t = captura.get(cv2.CAP_PROP_POS_MSEC) / 1000
            panel = np.full_like(frame, 255) if modo == "separado" else frame
            texto = "fuera de los tramos"

            i = buscar(tiempos_json, t)
            if i is not None:
                observado = np.array(frames_json[i]["xy"])
                score = np.array(frames_json[i]["score"])
                fiables = score >= MIN_VISIBILIDAD
                dibujar_esqueleto(frame, observado, COLOR_PUNTO_PREDETERMINADO, 2, fiables)
                texto = "fuera de una repeticion"

                j = buscar(tiempos_alineados, tiempos_json[i], 1e-3)
                if j is not None:
                    clave, yaw, pitch, n_rep = alineacion[tiempos_alineados[j]]
                    proyeccion = proyectar(plantilla_xyz[clave], yaw, pitch)
                    pesos = np.where(fiables, score, 0.0)
                    pesos[list(VIRTUALES)] = 0
                    if pesos.sum() > 0:
                        en_pixeles, error = procrustes_2d(proyeccion, observado, pesos)
                        errores.append(error)
                        dibujar_esqueleto(panel, en_pixeles, COLOR_PLANTILLA, 3)
                        texto = (f"rep {n_rep}  fotograma clave {clave + 1}/{len(plantilla_xyz)}  "
                                 f"yaw {yaw}  pitch {pitch}  error {error:.2f} torsos")

            escribir(frame, f"t={t:.2f}s  {texto}", 15, 25)
            escribir(frame, "RTMPose", 15, 50, COLOR_PUNTO_PREDETERMINADO)
            escribir(frame, "Plantilla 3D", 15, 70, COLOR_PLANTILLA)
            salida = np.hstack([frame, panel]) if modo == "separado" else frame
            escritor.write(salida)

            if mostrar:
                cv2.imshow("Plantilla 3D", salida)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
    finally:
        captura.release()
        escritor.release()
        if mostrar:
            cv2.destroyAllWindows()

    medio = f"error medio de la plantilla {np.mean(errores):.3f} torsos ({len(errores)} frames)" if errores else "ninguna repetición alineada"
    return "\n".join(resumen + [f"    {medio}"])


def visualizar_giratorio(plantilla, ruta_salida, mostrar=False, fps=30, vueltas=2, lado=720, pitch=15):
    """
    La plantilla sola, reproducida a su ritmo (duración de cada fotograma clave) mientras la cámara gira 360° por repetición.
    El cuadrado del suelo ayuda a ver la profundidad.
    """
    fotogramas = plantilla["fotogramas"]
    duracion_rep = sum(f["duracion"] for f in fotogramas) or 1.0
    suelo = np.array([[x, 0, z] for x, z in ((-1.5, -1.5), (1.5, -1.5), (1.5, 1.5), (-1.5, 1.5))])
    escala, centro = lado / 4.5, np.array([lado / 2, lado * 0.8])

    Path(ruta_salida).parent.mkdir(parents=True, exist_ok=True)
    escritor = cv2.VideoWriter(str(ruta_salida), cv2.VideoWriter_fourcc(*"mp4v"), fps, (lado, lado))
    try:
        for n in range(int(vueltas * duracion_rep * fps)):
            t_rep = (n / fps) % duracion_rep
            k = 0
            while k + 1 < len(fotogramas) and fotogramas[k + 1]["t"] - fotogramas[0]["t"] <= t_rep:
                k += 1
            yaw = (360 * n / (duracion_rep * fps)) % 360

            imagen = np.full((lado, lado, 3), 255, np.uint8)
            esquinas = (proyectar(suelo, yaw, pitch) * escala + centro).astype(np.int32)
            cv2.polylines(imagen, [esquinas], True, (200, 200, 200), 1, cv2.LINE_AA)
            dibujar_esqueleto(imagen, proyectar(fotogramas[k]["xyz"], yaw, pitch) * escala + centro, COLOR_PLANTILLA, 3)
            escribir(imagen, f"{plantilla['tecnica']}  fotograma clave {k + 1}/{len(fotogramas)}  t={t_rep:.2f}s", 15, 25, (0, 0, 0))
            escribir(imagen, f"yaw {yaw:5.1f}  pitch {pitch}", 15, 45, (0, 0, 0))
            escritor.write(imagen)

            if mostrar:
                cv2.imshow("Plantilla 3D", imagen)
                if cv2.waitKey(int(1000 / fps)) & 0xFF == ord("q"):
                    break
    finally:
        escritor.release()
        if mostrar:
            cv2.destroyAllWindows()
    return f"    {len(fotogramas)} fotogramas clave, {duracion_rep:.2f} s por repetición, {vueltas} vueltas"


def main(tecnicas, modo="superpuesto", mostrar=False):
    if modo not in ("superpuesto", "separado", "giratorio"):
        print(f"Modo desconocido: {modo} (superpuesto, separado o giratorio)")
        return
    if not tecnicas:
        tecnicas = sorted(p.stem for p in Path("jason/plantillas").glob("*.json"))

    for nombre in tecnicas:
        ruta_plantilla = Path("jason/plantillas") / f"{nombre}.json"
        if not ruta_plantilla.exists():
            print(f"No existe {ruta_plantilla} (genera primero con plantilla_3d.py)")
            continue
        plantilla = json.loads(ruta_plantilla.read_text(encoding="utf-8"))
        ruta_salida = Path("revision") / f"{nombre}_plantilla_{modo}.mp4"

        if modo == "giratorio":
            print(f"NUEVO {ruta_salida}\n" + visualizar_giratorio(plantilla, ruta_salida, mostrar))
            continue

        ruta_tecnica = Path("jason/tecnicas") / f"{nombre}.json"
        video = next((Path("videos") / f"{nombre}{e}" for e in EXTENSIONES if (Path("videos") / f"{nombre}{e}").exists()), None)
        if not ruta_tecnica.exists() or video is None:
            print(f"Faltan {ruta_tecnica} o videos/{nombre}.* (el modo giratorio no los necesita)")
            continue
        tecnica = json.loads(ruta_tecnica.read_text(encoding="utf-8"))
        print(f"NUEVO {ruta_salida} <- {video}\n" + visualizar_video(video, tecnica, plantilla, modo, ruta_salida, mostrar))


if __name__ == "__main__":
    argumentos = sys.argv[1:]
    modo = next((a.split("=", 1)[1] for a in argumentos if a.startswith("--modo=")), "superpuesto")
    main([a for a in argumentos if not a.startswith("--")], modo=modo, mostrar="--mostrar" in argumentos)