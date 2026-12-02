"""
Extrae el esqueleto (RTMPose, Halpe26) de cada fotograma de un vídeo de referencia y lo guarda en un JSON.
Solo se guardan datos crudos (píxeles + scores): el suavizado, la normalización, el recorte de repeticiones
y la plantilla 3D se hacen después, así no hay que volver a pasar el vídeo por el modelo si cambia algo.
"""
import json
from pathlib import Path
import cv2
import numpy as np
import onnxruntime
from rtmlib import BodyWithFeet, draw_skeleton
from config import NOMBRES, MIN_VISIBILIDAD
from utils import json_legible


def crear_modelo(modo="performance"):
    """
    Crea el modelo de pose. Offline usamos 'performance' (YOLOX-x + RTMPose-x 384x288): misma definición Halpe26
    que el 'lightweight' de tracker_pose.py, pero más preciso. Usa la GPU si onnxruntime la encuentra.
    """
    if hasattr(onnxruntime, "preload_dlls"): # Carga las librerías CUDA/cuDNN instaladas con pip (paquetes nvidia-*)
        onnxruntime.preload_dlls()
    dispositivo = "cuda" if "CUDAExecutionProvider" in onnxruntime.get_available_providers() else "cpu"
    return BodyWithFeet(mode=modo, backend="onnxruntime", device=dispositivo), dispositivo


def tramo_de(t, tramos):
    """
    Devuelve el índice del tramo al que pertenece el instante t (en segundos) o None si cae fuera de todos
    (p. ej. mientras el vídeo cambia de vista).
    """
    for i, tramo in enumerate(tramos):
        if tramo["inicio"] <= t <= tramo["fin"]:
            return i
    return None


def detectar_secuencia(ruta_video, modelo, tramos=None, ruta_revision=None):
    """
    Pasa el modelo por cada fotograma de los tramos indicados. Sin cv2.flip: el espejo solo es para la webcam.
    Si se da ruta_revision, guarda un vídeo con el esqueleto dibujado para comprobarlo a ojo.
    """
    captura = cv2.VideoCapture(str(ruta_video))
    if not captura.isOpened():
        raise ValueError(f"No se puede abrir el vídeo {ruta_video}")

    fps = captura.get(cv2.CAP_PROP_FPS)
    ancho = int(captura.get(cv2.CAP_PROP_FRAME_WIDTH))
    alto = int(captura.get(cv2.CAP_PROP_FRAME_HEIGHT))
    tramos = tramos or [{"vista": "desconocida", "inicio": 0, "fin": float("inf")}]
    salida = [{**tramo, "frames": []} for tramo in tramos]

    revision = None
    if ruta_revision is not None:
        Path(ruta_revision).parent.mkdir(parents=True, exist_ok=True)
        revision = cv2.VideoWriter(str(ruta_revision), cv2.VideoWriter_fourcc(*"mp4v"), fps or 30, (ancho, alto))

    try:
        while True:
            ok, frame = captura.read()
            if not ok:
                break

            t = captura.get(cv2.CAP_PROP_POS_MSEC) / 1000 # tiempo real del fotograma (fps variables / duplicados)
            i = tramo_de(t, tramos)
            if i is None:
                continue

            keypoints, scores = modelo(frame) # (N, 26, 2) en píxeles de la imagen completa y (N, 26)
            persona = int(np.argmax(scores.mean(axis=1))) # Solo hay una persona: la de mayor confianza

            salida[i]["frames"].append({
                "t": round(t, 3),
                "xy": np.round(keypoints[persona], 1).tolist(),
                "score": np.round(scores[persona], 3).tolist(),
            })

            if revision is not None:
                dibujo = draw_skeleton(frame.copy(), keypoints[persona:persona + 1], scores[persona:persona + 1], kpt_thr=MIN_VISIBILIDAD)
                cv2.putText(dibujo, f"{salida[i]['vista']}  t={t:.2f}s", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
                revision.write(dibujo)
    finally:
        captura.release()
        if revision is not None:
            revision.release()

    return salida, ancho, alto, fps


def registrar_tecnica_desde_video(ruta_video, ruta_salida_json, nombre_tecnica, modelo, modo, tramos=None, ruta_revision=None):
    """
    Guarda en un JSON la secuencia de esqueletos del vídeo, separada por tramos (vista frontal / lateral).
    """
    secuencia, ancho, alto, fps = detectar_secuencia(ruta_video, modelo, tramos, ruta_revision)

    contenido = {
        "tecnica": nombre_tecnica,
        "video": Path(ruta_video).name,
        "modelo": {"libreria": "rtmlib", "clase": "BodyWithFeet", "modo": modo, "formato": "halpe26"},
        "resolucion": [ancho, alto],
        "fps": round(fps, 3),
        "puntos": NOMBRES, # orden de las filas de "xy" y "score"
        "tramos": secuencia,
    }

    salida = Path(ruta_salida_json)
    salida.parent.mkdir(parents=True, exist_ok=True)
    with salida.open("w", encoding="utf-8") as f:
        f.write(json_legible(contenido))

    return contenido

