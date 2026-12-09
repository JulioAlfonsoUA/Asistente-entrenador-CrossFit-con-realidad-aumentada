"""
Archivo dedicado a comparar la tecnica del usuario con la esperada. Toma la posición del usuario en un instante,
se evalua cada uno de los instantes haciendo la rotación-proyecciónXY y seleccionando el frame exacto del ejercicio
que más se asemeja. En caso de que ninguno se acerce mucho a la postura del usuario, se considera que no está haciendo
dicha técnica.
"""

import numpy as np
from config import (
    ERROR_MAXIMO, UMBRAL_APROBADO, ANGULOS, MIN_PUNTOS, MIN_VISIBILIDAD
)
from utils import (
    extraer_puntos, medir_angulos, puntos_fuera_de_imagen, indice, rotacion_proyeccionXY, cargar_tecnica, rotacion_rodrigues
)
import itertools

def nota_angulo(error):
    """
    Ecuación de cálculo de error. La nota es una ecuación lineal porque no queríamos complicarnos muhco
    """
    return max(0.0, 1.0 - abs(error) / ERROR_MAXIMO)

def normalizar_2d(puntos, peso):
    """
    Centra los puntos en su media ponderada y los escala a tamaño 1: así se comparan formas, no posiciones ni tamaños.
    """
    centro = (puntos * peso[..., None]).sum(-2, keepdims=True) / peso.sum(-1)[..., None, None]
    centrados = puntos - centro
    tamano = np.sqrt((peso * (centrados ** 2).sum(-1)).sum(-1) / peso.sum(-1))
    return centrados / tamano[..., None, None]

def calcular_rotacion(landmarks, visibilidad, fotogramas, yaws=np.arange(0, 360, 10), pitchs=np.arange(-30, 76, 10), rolls=np.arange(-30, 31, 10)) -> dict:
    """
    Prueba todas las rotaciones de todos los fotogramas de la plantilla y se queda con la que más se parece al usuario. Suena sencillo, hasta que te 
    pones con ello. Tuve que normalizar y pesarlo según su visibilidad. 
    """
    visible = np.where(np.asarray(visibilidad) >= MIN_VISIBILIDAD, np.asarray(visibilidad), 0.0)
    rotaciones = list(itertools.product(yaws, pitchs, rolls))
    R = np.array([(rotacion_rodrigues((0, 0, 1), r) @ rotacion_rodrigues((1, 0, 0), p) @ rotacion_rodrigues((0, 1, 0), y))[:2] for y, p, r in rotaciones])
    X = np.array([f["XYZ"] for f in fotogramas])
    peso = visible[None] * np.array([f["score"] for f in fotogramas])
    peso_vistas = np.broadcast_to(peso[:, None], (len(X), len(R), X.shape[1]))

    proyecciones = np.einsum("vij,fnj->fvni", R, X)
    plantilla = normalizar_2d(proyecciones, peso_vistas)
    usuario = normalizar_2d(np.broadcast_to(np.asarray(landmarks, dtype=np.float64), proyecciones.shape), peso_vistas)

    errores = (peso[:, None] * ((plantilla - usuario) ** 2).sum(-1)).sum(-1) / peso.sum(-1)[:, None]
    errores = np.where(np.isnan(errores), np.inf, errores)  # fotogramas sin ningún punto en común (con NONE)
    f, v = np.unravel_index(np.argmin(errores), errores.shape)
    yaw, pitch, roll = rotaciones[v]
    return {
        "fotograma": int(f), 
        "t": fotogramas[f]["t"], 
        "yaw": float(yaw), 
        "pitch": float(pitch),
        "roll": float(roll), 
        "error": float(errores[f, v])
    }


def angulos_usuario(landmarks, visibilidad, ancho : int, alto : int) -> dict | None:
    """
    Mide los ángulos del usuario una sola vez. Un punto fuera de la imagen o poco visible solo anula los ángulos que lo usan
    """
    puntos, visibilidad = extraer_puntos(landmarks, visibilidad)
    if puntos.size == 0:
        return None

    medidos = medir_angulos(puntos, ANGULOS, visibilidad)
    fuera = puntos_fuera_de_imagen(puntos, ancho, alto)

    for clave, datos in ANGULOS["angulos"].items():
        if any(indice(punto) in fuera for punto in datos["puntos"]): # el modelo se lo ha inventado
            medidos[clave] = None

    return medidos

def angulos_plantilla(fotograma : dict, yaw : float, pitch : float, roll : float) -> dict:
    """
    Gira la plantilla 3D para verla desde (yaw, pitch, roll), la proyecta en XY y mide sus ángulos.
    El score de la plantilla hace de visibilidad.
    """
    proyectados = rotacion_proyeccionXY(fotograma["XYZ"], yaw, pitch, roll)
    return medir_angulos(proyectados, ANGULOS, np.array(fotograma["score"], dtype=np.float64))

def comparar_pose(observados : dict, esperados : dict) -> dict:
    """
    Compara los ángulos del usuario en un instante frente a los de un fotograma (ya girado) de la técnica original.
    """
    detalle = {}
    for clave, datos in ANGULOS["angulos"].items():
        observado = observados.get(clave)
        objetivo = esperados.get(clave)
        error = None if observado is None or objetivo is None else observado - objetivo

        detalle[clave] = {
            "vertice": datos["puntos"][1],
            "detectado": None if observado is None else round(observado, 1),
            "objetivo": None if objetivo is None else round(objetivo, 1),
            "error": None if error is None else round(error, 1),
            "nota": None if error is None else round(100 * nota_angulo(error), 1),
        }

    exigidos = {clave: d for clave, d in detalle.items() if d["objetivo"] is not None}
    sin_medir = [clave for clave, dato in detalle.items() if dato["nota"] is None]
    notas = [dato["nota"] for dato in detalle.values() if dato["nota"] is not None]

    cobertura = len(notas) / len(exigidos) if detalle else 0.0
    nota = 100.0 * float(np.mean(notas)) if notas else None

    resultado = {
        "detectado": nota is not None and cobertura >= MIN_PUNTOS and nota >= UMBRAL_APROBADO,
        "avisos": [],
        "instante": {},
        "nota": nota,
        "cobertura": cobertura,
        "angulos_sin_medir": sin_medir,
        "detalle": detalle,
    }

    if sin_medir:
        resultado["avisos"].append("No se ven bien: " + ", ".join(clave.replace("_", " ") for clave in sin_medir))

    return resultado

def comparar_tecnica(landmarks, visibilidad, ruta_tecnica : str, ancho : int, alto : int) -> dict:
    """
    Calcula la rotación del usuario, gira cada fotograma de la técnica con ella
    y se queda con el que mejor puntúa.
    """
    observados = angulos_usuario(landmarks, visibilidad, ancho, alto)
    if observados is None:
        return {
            "detectado": False,
            "avisos": ["No se detecta ninguna persona"],
            "instante": {},
            "nota": None,
            "cobertura": None,
            "angulos_sin_medir": []
        }

    tecnica = cargar_tecnica(ruta_tecnica)
    datos = calcular_rotacion(landmarks, visibilidad, tecnica)
    esperados = angulos_plantilla(tecnica[datos["fotograma"]], datos["yaw"], datos["pitch"], datos["roll"])

    resultado = comparar_pose(observados, esperados)
    resultado["instante"] = {"fotograma": datos["fotograma"], "t": datos["t"]}
    resultado["vista"] = {"yaw": datos["yaw"], "pitch": datos["pitch"], "roll": datos["roll"], "error": datos["error"]}

    if resultado["nota"] is None or not resultado["detectado"]:
        resultado["avisos"].insert(0, "No se ha detectado técnica")
    return resultado