"""
Codigo para debuguear y obtener datos del esqueleto (con la cámara del PC)
"""
import numpy as np
import time
import cv2
import contextlib
import onnxruntime
from rtmlib import BodyWithFeet
from rtmlib.visualization.skeleton import halpe26
from config import CAMERA_INDEX, ANGULOS
from utils import extraer_puntos, medir_angulos, dibujar_esqueleto
from FiltroKalman import FiltroEsqueleto


def main():
    cap = cv2.VideoCapture(CAMERA_INDEX)
    if not cap.isOpened():
        print("No se pudo o no se encontro ninguna cámara.")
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
            filtrado = filtro.actualizar(puntos, visibilidad, t)
            visibilidad = filtro.normalizar_visibilidad(filtrado, visibilidad)

            medidos = medir_angulos(filtrado, ANGULOS, visibilidad)
            dibujar_esqueleto(frame, np.nan_to_num(filtrado), visibilidad, medidos)
            
            cv2.imshow("Esqueleto", frame)

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()