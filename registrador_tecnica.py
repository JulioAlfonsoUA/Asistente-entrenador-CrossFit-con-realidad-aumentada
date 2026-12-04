"""
Extrae el esqueleto RTMpose 2d de cada fotograma de un vídeo de referencia y lo guarda en un JSON.
Unica y exclusivamente se guardan datos crudos puntos y scores (visibilidad). Se le aplica el suavizado
porque debe ejecutarse como si fuera en tiempo real.
"""
import cv2
from pathlib import Path
import numpy as np
from FiltroKalman import FiltroEsqueleto
from config import ANGULOS
from utils import json_legible, extraer_puntos, dibujar_esqueleto, medir_angulos

def registrar_tecnica_con_video(
        ruta_video : str, 
        ruta_json_resultante : str, 
        nombre_tecnica : str, 
        modelo, 
        modo, 
        tramos : dict = None, 
        ruta_revision : str = None
    ) -> dict:
    """
    Guarda en un json toda la secuencia de esquueletos del video, separada por tramos.
    """
    secuencia, ancho, alto, fps = detectar_secuencia(ruta_video, modelo, tramos, ruta_revision)

    contenido = {
        "tecnica" : nombre_tecnica,
        "video" : Path(ruta_video).name,
        "modo" : modo,
        "resolucion" : [ancho, alto],
        "fps" : round(fps, 3),
        "tramos" : secuencia
    }

    salida = Path(ruta_json_resultante)
    salida.parent.mkdir(parents=True, exist_ok=True)
    with salida.open("w", encoding="utf-8") as f:
        f.write(json_legible(contenido))

    return contenido

def detectar_secuencia(ruta_video : str, modelo, tramos : dict = None, ruta_revision : Path = None):
    """
    Se genera el esqueleto por cada fotograma del video. 
    ruta_revision guarda el video con el esqueleto dibujado para trazabilidad.
    """

    captura = cv2.VideoCapture(str(ruta_video))
    if not captura.isOpened():
        raise ValueError(f"No se pudo abrir el video {ruta_video}")

    fps = captura.get(cv2.CAP_PROP_FPS)
    ancho = int(captura.get(cv2.CAP_PROP_FRAME_WIDTH))
    alto = int(captura.get(cv2.CAP_PROP_FRAME_HEIGHT))
    tramos = tramos or [{"vista" : "?????", "inicio" : 0, "fin" : float("inf")}]
    salida = [{**tramo, "frames" : []} for tramo in tramos]

    if ruta_revision:
        Path(ruta_revision).parent.mkdir(parents=True, exist_ok=True)
        revision = cv2.VideoWriter(str(ruta_revision), cv2.VideoWriter_fourcc(*"mp4v"), fps or 30, (ancho, alto))

    filtro = FiltroEsqueleto()

    try:
        while True:
            ok, frame = captura.read()
            if not ok:
                break

            t = captura.get(cv2.CAP_PROP_POS_MSEC) / 1000
            i = tramo_exacto(t, tramos)
            if i is None:
                continue

            keypoints, scores = modelo(frame)
            persona = int(np.argmax(scores.mean(axis=1))) # Equivalente a num_poses=1: la persona con mayor confianza

            puntos, visibilidad = extraer_puntos(keypoints[persona], scores[persona])
            filtrado = filtro.actualizar(puntos, visibilidad, t)
            visibilidad = filtro.normalizar_visibilidad(filtrado, visibilidad)

            if ruta_revision:
                medidos = medir_angulos(filtrado, ANGULOS, visibilidad)
                dibujo = dibujar_esqueleto(frame, filtrado, visibilidad, medidos)
                cv2.putText(dibujo, f"{salida[i]['vista']}          t={t:.2f}s", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
                revision.write(dibujo)

            salida[i]["frames"].append({
                "t" : round(t, 3),
                "XY" : np.round(np.nan_to_num(filtrado), 1).tolist(),
                "score" : np.round(visibilidad, 3).tolist()
            })

    finally:
        captura.release()
        if ruta_revision:
            revision.release()

    return salida, ancho, alto, fps

def tramo_exacto(t : float, tramos : dict):
    for i, tramo in enumerate(tramos):
        if tramo["inicio"] <= t <= tramo["fin"]:
            return i

    return None