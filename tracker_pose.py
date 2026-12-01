"""
Codigo para debuguear y obtener datos del esqueleto (con la cámara del PC)
"""
import numpy as np
import time
import cv2
import mediapipe as mp
from config import (
    COLOR_AMARILLO, COLOR_PUNTO_CORRECTO, COLOR_PUNTO_INCORRECTO, COLOR_HUESO, COLOR_PUNTO_PREDETERMINADO, MIN_VISIBILIDAD, CAMERA_INDEX,
    MODEL_PATH, ANGULOS, COLOR_TEXTO, NOMBRES, NOMBRES_EN_PANTALLA, Q_PREDETERMINADO
)
from utils import extraer_puntos, medir_angulos, indice
from FiltroKalman import FiltroEsqueleto

CONEXIONES = [(c.start, c.end) for c in mp.tasks.vision.PoseLandmarksConnections.POSE_LANDMARKS]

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

def dibujar_esqueleto(frame, landmarks, medidos=None, comparacion=None):
    """
    Dibuja huesos y puntos del esqueleto.
    """
    alto, ancho = frame.shape[0], frame.shape[1]

    puntos = [(int(punto.x * ancho), int(punto.y * alto)) for punto in landmarks]
    visibles = [punto.visibility >= MIN_VISIBILIDAD for punto in landmarks]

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

    options = mp.tasks.vision.PoseLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=MODEL_PATH),
        running_mode=mp.tasks.vision.RunningMode.VIDEO,
        num_poses=1,
    )

    filtro = FiltroEsqueleto()
    t0 = time.monotonic()
    cv2.namedWindow("Esqueleto", cv2.WINDOW_NORMAL or cv2.WINDOW_KEEPRATIO)
    escalar = True

    with mp.tasks.vision.PoseLandmarker.create_from_options(options) as landmarker:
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
            
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            
            t = time.monotonic() - t0
            result = landmarker.detect_for_video(mp_image, int(t * 1000))

            if (cv2.waitKey(1) & 0xFF) in (27, ord("q")): # Salir con "q"
                break

            if not result.pose_landmarks:
                cv2.putText(frame, "No se detecta ninguna persona", (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
                cv2.imshow("Esqueleto", frame)
                continue

            puntos, visibilidad = extraer_puntos(result.pose_world_landmarks[0])
            filtrado = filtro.actualizar(puntos, visibilidad, t, Q_PREDETERMINADO)
            visibilidad[np.isnan(filtrado[:, 0])] = 0.0 # puntos perdidos por el filtro. No visibles

            medidos = medir_angulos(filtrado, ANGULOS, visibilidad)
            dibujar_esqueleto(frame, result.pose_landmarks[0], medidos)
            
            cv2.imshow("Esqueleto", frame)

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
