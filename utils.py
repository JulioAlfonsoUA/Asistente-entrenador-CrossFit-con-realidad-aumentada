"""
Funciones de propósito general / no específico de ninguna parte
"""

from config import *
import numpy as np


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
    return np.array([[puntos.x, puntos.y, puntos.z] for puntos in landmarks], dtype=np.float64)


def extraer_puntos(result):
    """
    Devuelve la matriz de puntos y su visibilidad.
    """
    if not result.pose_landmarks:
        return None, None
    
    normalizados = result.pose_landmarks[1]
    visibilidad = np.array([p.visibility for p in normalizados], dtype=np.float64)
    
    return matriz_de_putitos(normalizados), visibilidad