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
from config import (
    COLOR_AMARILLO, COLOR_PUNTO_CORRECTO, COLOR_PUNTO_INCORRECTO, COLOR_HUESO, COLOR_PUNTO_PREDETERMINADO, MIN_VISIBILIDAD, CAMERA_INDEX,
    ANGULOS, COLOR_TEXTO, NOMBRES, NOMBRES_EN_PANTALLA
)
from utils import extraer_puntos, medir_angulos, indice
from FiltroKalman import FiltroEsqueleto

ID_HALPE26 = {p["name"]: p["id"] for p in halpe26["keypoint_info"].values()}
OCULTAR = {"head", "neck", "hip"}  # puntos virtuales de Halpe26
ARISTAS_OCULTAS = {("head", "neck"), ("neck", "hip"), ("neck", "left_shoulder"), ("neck", "right_shoulder"),
                   ("left_hip", "hip"), ("right_hip", "hip"),
                   ("left_ear", "left_shoulder"), ("right_ear", "right_shoulder")}  # oreja–hombro
CONEXIONES = [(ID_HALPE26[a], ID_HALPE26[b]) for a, b in (c["link"] for c in halpe26["skeleton_info"].values())
              if (a, b) not in ARISTAS_OCULTAS] + [(5, 6), (11, 12), (5, 11), (6, 12)]  # torso como en MediaPipe
def escribir(frame, texto, x, y, color=COLOR_TEXTO):
    cv2.putText(frame, texto, (x,y), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0,0,0), 3, cv2.LINE_AA)
    cv2.putText(frame, texto, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1, cv2.LINE_AA)

def color_angulo(error, tolerancia, tolerancia_minima):
    """
    Cambia el color de una arista según el error. Si está a mitad de camino entre
    fallo total y acierto total, cambia gradualmente su color
    """

    if error is None or abs(error) >= tolerancia_minima: # Mirar este caso 
        return COLOR_PUNTO_INCORRECTO

    if abs(error) <= tolerancia:
        return COLOR_PUNTO_CORRECTO

    t = (abs(error) - tolerancia) / (tolerancia_minima - tolerancia)
    if t <= 0.5:
        return gradiente_colores(COLOR_PUNTO_CORRECTO, COLOR_AMARILLO, t * 2.0)
    
    else:
        return gradiente_colores(COLOR_AMARILLO, COLOR_PUNTO_INCORRECTO, (t - 0.5) * 2.0)

def gradiente_colores(color_origen, color_fin, t):
    return tuple(
        int(round(c1 + (c2 - c1) * t)) 
        for c1, c2 in zip(color_origen, color_fin)
    )

def etiquetas_vertices(medidos):
    """
    Textos de los ángulos agrupados por véritice. El nombre del vértice solo se pone en las articulaciones NOMBRES_EN_PANTALLA
    """


    etiquetas = {}
    for clave, datos in ANGULOS["angulos"].items():
        vertice = indice(datos["puntos"][1])
        valor = "--" if medidos.get(clave) is None else f"{medidos[clave]:.0f}"

        tipo = clave.rsplit("_", 1)[0]
        nombre = NOMBRES[vertice] if tipo in NOMBRES_EN_PANTALLA else tipo.replace("_", "-")

        etiquetas.setdefault(vertice, []).append((clave, f"{nombre} {valor}"))

    return etiquetas

def dibujar_esqueleto(frame, landmarks, visibilidad, medidos=None, comparacion=None):
    """
    Dibuja huesos y puntos del esqueleto.
    """
    alto, ancho = frame.shape[0], frame.shape[1]

    puntos = [(int(x), int(y)) for x, y in landmarks]
    visibles = [v >= MIN_VISIBILIDAD for v in visibilidad]

    for i, j in CONEXIONES: # Dibuja los huesos
        if visibles[i] and visibles[j]:
            cv2.line(frame, puntos[i], puntos[j], COLOR_HUESO, 2)

    color_por_angulo, color_por_vertice = {}, {}
    for i, punto in enumerate(puntos): # Dibuja cada vértice
        if visibles[i]:
            cv2.circle(frame, punto, 4, color_por_vertice.get(i, COLOR_PUNTO_PREDETERMINADO), -1)

    if medidos is None:
        return

    for vertice, lineas in etiquetas_vertices(medidos).items(): # Texto de cada vértice
        if visibles[vertice]:
            x, y = puntos[vertice]
            for n, (clave, texto) in enumerate(lineas):
                escribir(frame, texto, x + 8, y - 6 + 16 * n, color_por_angulo.get(clave, COLOR_TEXTO))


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
            visibilidad[np.isnan(filtrado[:, 0])] = 0.0 # puntos perdidos por el filtro. No visibles

            if np.isnan(filtrado).any():
                print("NaN en:", np.where(np.isnan(filtrado).any(axis=1))[0])

            medidos = medir_angulos(filtrado, ANGULOS, visibilidad)
            dibujar_esqueleto(frame, np.nan_to_num(filtrado), scores[persona], medidos)
            
            cv2.imshow("Esqueleto", frame)

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()