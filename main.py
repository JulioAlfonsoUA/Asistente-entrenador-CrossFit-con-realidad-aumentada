"""
Archivo donde concluye todo el trabajo sobre el análisis de la técnica del usuario. Captura, ya sea un video o la cámara del dipositivo,
el usuario con su esqueleto -> se filtra -> se evalúa cada instante de la cámara con la técnica correspondiente y colorea los vertices que
peor lo han hecho.
"""
import numpy as np
import time
import cv2
import contextlib
import onnxruntime
from pathlib import Path
from rtmlib import BodyWithFeet
from config import CAMERA_INDEX, ANGULOS, CAMARA_ACTIVADA, VIDEO_ACTIVADO
from utils import extraer_puntos, medir_angulos, dibujar_esqueleto
from tecnica import comparar_tecnica
from FiltroKalman import FiltroEsqueleto


def main(tecnica : str, camara : bool = CAMARA_ACTIVADA, video : bool = VIDEO_ACTIVADO):
    if video and not camara:
        ruta_tecnica = Path(tecnica)
    else:
        print("Que pichas quiere que te enseñe si no me das nada tontito?????")
    
    cap = cv2.VideoCapture(CAMERA_INDEX if camara else "videos" + ruta_tecnica)
    if not cap.isOpened():
        print("No se pudo o no se encontro ninguna cámara / video.")
        return

    if hasattr(onnxruntime, "preload_dlls"): # Carga las librerías CUDA/cuDNN instaladas con pip (paquetes nvidia-*)
        onnxruntime.preload_dlls()
    dispositivo = "cuda" if "CUDAExecutionProvider" in onnxruntime.get_available_providers() else "cpu"

    filtro = FiltroEsqueleto()
    t0 = time.monotonic()
    cv2.namedWindow("Esqueleto", cv2.WINDOW_NORMAL or cv2.WINDOW_KEEPRATIO)
    escalar = True

    with contextlib.nullcontext(BodyWithFeet(mode="lightweight", backend="onnxruntime", device=dispositivo)) as landmarker:
        while True:
            ok, frame = cap.read()
            if not ok:
                print("No se pudo leer un frame de la cámara :(")
                break

            frame = cv2.flip(frame, 1)
            alto, ancho = frame.shape[0], frame.shape[1]
            if escalar:
                cv2.resizeWindow("Esqueleto", ancho * 2, alto * 2)
                escalar = False
            
            t = time.monotonic() - t0
            keypoints, scores = landmarker(frame)

            if (cv2.waitKey(1) & 0xFF) in (27, ord("q")): # Salir con "q"
                break

            if len(keypoints) == 0:
                cv2.putText(frame, "No se detecta ninguna persona", (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
                cv2.imshow("Esqueleto", frame)
                continue

            persona = int(np.argmax(scores.mean(axis=1))) # Equivalente a num_poses=1: la persona con mayor confianza
            puntos, visibilidad = extraer_puntos(keypoints[persona], scores[persona])
            filtrado, visibilidad = filtro.actualizar(puntos, visibilidad, t)

            medidos = medir_angulos(filtrado, ANGULOS, visibilidad)
            comparacion = comparar_tecnica(keypoints[persona], tecnica, ancho, alto) if keypoints else None
            frame = dibujar_esqueleto(frame, np.nan_to_num(filtrado), visibilidad, medidos, comparacion)
            
            cv2.imshow("Esqueleto", frame)

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()