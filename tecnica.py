"""
Archivo dedicado a comparar la tecnica del usuario con la esperada. Toma la posición del usuario en un instante,
se evalua cada uno de los instantes haciendo la rotación-proyecciónXY y seleccionando el frame exacto del ejercicio
que más se asemeja. En caso de que ninguno se acerce mucho a la postura del usuario, se considera que no está haciendo
dicha técnica.
"""

import copy
import json
import numpy as np
from config import (
    ERROR_MAXIMO, UMBRAL_APROBADO, NOMBRES, IDX, PESO_POR_DEFECTO, COBERTURA_MINIMA
)
from utils import (
    angulos_relevantes, extraer_puntos, medir_angulos, puntos_fuera_de_imagen, indice
)

def cargar_tecnica(ruta : str) -> json:
    """
    Carga la técnica de la ruta obtenida
    """
    with open(ruta, "r", encoding="utf-8") as f:
        return json.load(f)["fotogramas"]

def nota_angulo(error):
    """
    Ecuación de cálculo de error. La nota es una ecuación lineal porque no queríamos complicarnos muhco
    """
    return max(0.0, 1.0 - abs(error) / ERROR_MAXIMO)

def lado_opuesto(nombre : str) -> str:
    """
    Intercambia los lados. Por ejemplo, rodilla_derecha pasa a ser rodilla_izquierda y vice versa.
    """
    if nombre.endswith("_izq"):
        return nombre[:-4] + "_der"

    if nombre.endswith("_der"):
        return nombre[:-4] + "_izq"

    if "_izq_" in nombre: # para los puntos de la cara, aunque no sean útiles la verdad
        return nombre.replace("_izq_", "_der_")

    if "_der_" in nombre:
        return nombre.replace("_der_", "_izq_")

    return nombre

def punto_opuesto(punto : str | int) -> int:
    """
    Igual que lado_opuesto pero acepta también el índice del punto
    """
    if isinstance(punto, str):
        return lado_opuesto(punto)

    return IDX[lado_opuesto(NOMBRES[int(punto)])]

def espejar_pose(pose : dict):
    """
    Copia de la pose con la izquierda y la derecha intercambiadas. Los objetivos no cambian, solo de que lado son.
    Sirve para evaluar las posiciones independientemente de la direccion que tome el usuario.
    """
    espejo = copy.deepcopy(pose)
    espejo["angulos"] = {
        lado_opuesto(clave): {**datos, "puntos": [punto_opuesto(punto) for punto in datos["puntos"]]}
        for clave, datos in pose["angulos"].items()
    }
    return espejo

def comparar_pose(observados : dict, esperado : dict) -> dict:
    """
    Compara la téncica del usuario en un instante frente a otro instante de la téncnica original.
    """

    detalle = {}
    for clave, datos in angulos_relevantes(esperado):
        objetivo, observado = datos["objetivo"], observados.get(clave)
        error = None if observado is None else observado - objetivo

        detalle[clave] = {
            "observado": observado,
            "objetivo": objetivo,
            "tol": datos.get("tol"),
            "peso": float(datos.get("peso", PESO_POR_DEFECTO)),
            "error": error,
            "nota": None if error is None else nota_angulo(error)
        }

    resultado = {
        "estado": None,
        "puntuacion": None,
        "cobertura": 0.0,
        "avisos": [],
        "detalle": detalle
    }

    peso_total = sum(dato["peso"] for dato in detalle.values())
    medidos = [d for d in detalle.values() if d["nota"] is not None]
    peso_medido = sum(dato["peso"] for dato in medidos)
    resultado["cobertura"] = peso_medido / peso_total if peso_total > 0 else 0.0

    sin_medir = [clave for clave, dato in detalle.items() if dato["nota"] is None]
    if sin_medir:
        resultado["avisos"].append("No se ven bien: " + ", ".join(clave.replace("_", " ") for clave in sin_medir))

    resultado["puntuacion"] = 100.0 * sum(dato["nota"] for dato in medidos) / len(resultado)
    resultado["estado"] = "ok" if resultado["puntuacion"] >= UMBRAL_APROBADO else "fallo"
    
    return resultado


def comparar_una_version(result : dict, pose : dict, ancho : int, alto : int) -> dict:
    """
    Mide los ángulos y los compara. Un punto fuera de la imagen o poco visible solo anula los ángulos que lo usan
    """
    puntos, visibilidad = extraer_puntos(result, ancho, alto)
    if puntos is None: # se devuelven los ángulos sin valor para que se pinten como no medidos
        return {
            "estado": None,
            "Puntos malos": [],
            "avisos": ["No se detecta ninguna persona"],
            "detalle": ""
        }

    medidos = medir_angulos(puntos, pose, visibilidad)
    fuera = puntos_fuera_de_imagen(result)

    for clave, datos in angulos_relevantes(pose):
        if any(indice(punto) in fuera for punto in datos["puntos"]): # el modelo se lo ha inventado
            medidos[clave] = None

    resultado = comparar_pose(medidos, pose)
    return resultado


def comparar_tecnica(result, pose, ancho, alto):
    """
    Compara con la pose y con su espejo y se queda con la que mejor puntúa, así da igual con qué lado la hagas.
    En "lado" indica cuál ha ganado. Perfecto para usuarios como yo que se despistan con la posición.
    """
    original = comparar_una_version(result, pose, ancho, alto)
    espejo = comparar_una_version(result, espejar_pose(pose), ancho, alto)
    original["lado"], espejo["lado"] = "original", "espejo"

    if espejo["puntuacion"] is None:
        return original

    if original["puntuacion"] is None:
        return espejo

    return espejo if espejo["puntuacion"] > original["puntuacion"] else original