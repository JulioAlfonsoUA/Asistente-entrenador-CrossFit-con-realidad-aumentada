"""
Archivo dedicado a comparar la tecnica del usuario con la esperada. Toma la posición del usuario en un instante,
se evalua cada uno de los instantes haciendo la rotación-proyecciónXY y seleccionando el frame exacto del ejercicio
que más se asemeja. En caso de que ninguno se acerce mucho a la postura del usuario, se considera que no está haciendo
dicha técnica.
"""

import numpy as np
from config import (
    ERROR_MAXIMO, UMBRAL_APROBADO, ANGULOS, MIN_PUNTOS, IDX, HUESOS
)
from utils import (
    extraer_puntos, medir_angulos, puntos_fuera_de_imagen, indice, rotacion_proyeccionXY, cargar_tecnica
)

def nota_angulo(error):
    """
    Ecuación de cálculo de error. La nota es una ecuación lineal porque no queríamos complicarnos muhco
    """
    return max(0.0, 1.0 - abs(error) / ERROR_MAXIMO)

def calcular_rotacion(landmarks) -> tuple:
    """
    Calcula (yaw, pitch, roll) del usuario respecto a la cámara.
    - yaw: de frente los hombros miden 0.8 troncos (HUESOS) y de lado casi 0, así que cos(yaw) = ancho visto / ancho esperado.
      No sabemos si gira a la izquierda o a la derecha, por eso comparar_tecnica prueba yaw y -yaw.
    - pitch: con una sola foto no se puede separar del yaw, suponemos la cámara a la altura de la persona.
    - roll: girar la imagen no cambia ningún ángulo, así que da igual y lo dejamos a 0.
    """
    puntos = np.asarray(landmarks, dtype=np.float64)
    hombro_izq, hombro_der = puntos[IDX["hombro_izq"]], puntos[IDX["hombro_der"]]
    cadera_izq, cadera_der = puntos[IDX["cadera_izq"]], puntos[IDX["cadera_der"]]

    tronco = np.linalg.norm((hombro_izq + hombro_der) / 2 - (cadera_izq + cadera_der) / 2)
    ancho_hombros = np.linalg.norm(hombro_izq - hombro_der)
    if tronco == 0:
        return 0.0, 0.0, 0.0

    coseno = min(ancho_hombros / (HUESOS["hueso"]["ancho_hombros"] * tronco), 1.0)
    return float(np.degrees(np.arccos(coseno))), 0.0, 0.0

def resultado_vacio(aviso : str) -> dict:
    """
    Resultado cuando no se ha podido detectar la técnica
    """
    return {
        "detectado": False,
        "avisos": [aviso],
        "instante": {},
        "nota": None,
        "cobertura": None,
        "angulos_sin_medir": []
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
    for clave, objetivo in esperados.items():
        if objetivo is None: # la plantilla no ve bien ese ángulo, no se puede exigir
            continue

        observado = observados.get(clave)
        error = None if observado is None else observado - objetivo

        detalle[clave] = {
            "detectado": observado,
            "objetivo": objetivo,
            "error": error,
            "nota": None if error is None else nota_angulo(error)
        }

    sin_medir = [clave for clave, dato in detalle.items() if dato["nota"] is None]
    notas = [dato["nota"] for dato in detalle.values() if dato["nota"] is not None]

    cobertura = len(notas) / len(detalle) if detalle else 0.0
    nota = 100.0 * float(np.mean(notas)) if notas else None

    resultado = {
        "detectado": nota is not None and cobertura >= MIN_PUNTOS and nota >= UMBRAL_APROBADO,
        "avisos": [],
        "instante": {},
        "nota": nota,
        "cobertura": cobertura,
        "angulos_sin_medir": sin_medir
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
        return resultado_vacio("No se detecta ninguna persona")

    yaw, pitch, roll = calcular_rotacion(landmarks)

    mejor = None
    for i, fotograma in enumerate(cargar_tecnica(ruta_tecnica)):
        for signo in (1, -1): # girado hacia un lado o hacia el otro
            resultado = comparar_pose(observados, angulos_plantilla(fotograma, signo * yaw, pitch, roll))
            if resultado["nota"] is None:
                continue

            if mejor is None or resultado["nota"] > mejor["nota"]:
                resultado["instante"] = {"fotograma": i, "t": fotograma["t"]}
                mejor = resultado

    if mejor is None:
        return resultado_vacio("No se ha detectado técnica")

    if not mejor["detectado"]:
        mejor["avisos"].insert(0, "No se ha detectado técnica")

    return mejor
