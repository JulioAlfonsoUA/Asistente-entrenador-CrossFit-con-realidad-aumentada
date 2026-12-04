"""
Funciones de propósito general / no específico de ninguna parte
"""

from config import *
import json
import re
import numpy as np
import onnxruntime
from rtmlib import BodyWithFeet

q = lambda v: Q_MIN * (1 + BETA * np.square(np.abs(v)))

def rotacion_rodrigues(eje, angulo):
    ex, ey, ez = np.asarray(eje, dtype=np.float64) / np.linalg.norm(eje) # Normalización del eje
    c, s = np.cos(np.radians(angulo)), np.sin(np.radians(angulo))
    return np.array([
        [c + ex * ex * (1 - c), ex * ey * (1 - c) - ez * s, ex * ez * (1 - c) + ey * s],
        [ey * ex * (1 - c) + ez * s, c + ey * ey * (1 - c), ey * ez * (1 - c) - ex * s],
        [ez * ex * (1 - c) - ey * s, ez * ey * (1 - c) + ex * s, c + ez * ez * (1 - c)],
    ])

def rotacion_proyeccionXY(puntos, yaw, pitch=0.0, roll=0.0):
    """
    Gira la plantilla para verla desde (yaw, pitch, roll) y la proyecta sobre XY.
    """
    R = rotacion_rodrigues((0, 0, 1), roll) @ rotacion_rodrigues((1, 0, 0), pitch) @ rotacion_rodrigues((0, 1, 0), yaw)
    puntos = np.asarray(puntos, dtype=np.float64)
    return (puntos @ R.T)[..., :2]

def indice(p):
    """
    Recibe ya sea el índice o el nombre del punto y devuelve su índice. Se tomó esta decisión para evitar problemas con nuestro
    caos a la hora de programar. Somos muy despistados
    """
    return IDX[p] if isinstance(p, str) else int(p)

def matriz_de_putitos(landmarks):
    """
    Lista de puntos. Genera una matriz (N, 3)
    """
    return np.array(landmarks, dtype=np.float64)


def extraer_puntos(landmarks, visibilidad):
    """
    Devuelve la matriz de puntos y su visibilidad.
    """

    puntos = matriz_de_putitos(landmarks)
    visibilidad = np.array(visibilidad, dtype=np.float64)
    
    return puntos, visibilidad


def angulos_relevantes(pose):
    """
    Sevuelve el par (clave, datos) de los angulos de la postura que no están marcados como irrelevantes
    """
    return [(clave, datos) for clave, datos in pose["angulos"].items() if not no_relevante(datos)]

def no_relevante(datos):
    """
    Devuelve True si el ángulo está marcado como 'objetivo:null
    """
    return "objetivo" in datos and datos["objetivo"] is None


def teta(a, b, c):
    """
    Ángulo en grados sobre el vertice b apoyandose sobre los otros dos vertices a, c.
    """
    a, b, c = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64), np.asarray(c, dtype=np.float64)
    v1, v2 = a - b, c - b 
    coseno = np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2) + 1e-10) # +1e-10 para evitar divisiones por cero
    return float(np.degrees(np.arccos(np.clip(coseno, -1.0, 1.0))))


def medir_angulos(puntos, pose, visibilidad=None):
    """
    Mide los ángulos relevantes (no cuenta los 'objetivo':null). Devuelve los grados del punto o None si no tenía suficiente visibilidad
    """

    medidos = {}
    for clave, datos in angulos_relevantes(pose):
        ids = [indice(p) for p in datos["puntos"]]

        if visibilidad is not None and min(visibilidad[i] for i in ids) < MIN_VISIBILIDAD: # Si uno de los puntos no es lo suficientemente visible
            medidos[clave] = None
        
        else:
            medidos[clave] = teta(*puntos[ids])
    
    return medidos

def json_legible(contenido):
    """
    JSON con sangría, pero cada lista de números en una sola línea: un punto [x, y] por línea y los scores juntos.
    Con indent normal cada número iría en su propia línea y el fichero sería ilegible.
    """
    texto = json.dumps(contenido, indent=2, ensure_ascii=False)
    return re.sub(r"\[\s*([-+\d.eE,\s]+?)\s*\]", lambda m: "[" + ", ".join(m.group(1).split()).replace(",,", ",") + "]", texto)

def crear_modelo(modo="performance"):
    """
    Crea el modelo de pose. Offline usamos 'performance' (YOLOX-x + RTMPose-x 384x288): misma definición Halpe26
    que el 'lightweight' de tracker_pose.py, pero más preciso. Usa la GPU si onnxruntime la encuentra.
    """
    if hasattr(onnxruntime, "preload_dlls"): # Carga las librerías CUDA/cuDNN instaladas con pip (paquetes nvidia-*)
        onnxruntime.preload_dlls()
    dispositivo = "cuda" if "CUDAExecutionProvider" in onnxruntime.get_available_providers() else "cpu"
    return BodyWithFeet(mode=modo, backend="onnxruntime", device=dispositivo), dispositivo