"""
Funciones de propósito general / no específico de ninguna parte
"""

from config import *
import json, re, onnxruntime, cv2
import numpy as np
from rtmlib import BodyWithFeet

q = lambda v: Q_MIN * np.square(1 + BETA * np.abs(v))

def cargar_tecnica(ruta : str) -> json:
    """
    Carga la técnica de la ruta obtenida
    """
    with open(ruta, "r", encoding="utf-8") as f:
        return json.load(f)["fotogramas"]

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
    Mide los ángulos de pose["angulos"] (normalmente ANGULOS). Devuelve los grados del punto o None si no tenía suficiente visibilidad
    """

    medidos = {}
    for clave, datos in pose["angulos"].items():
        ids = [indice(p) for p in datos["puntos"]]

        if visibilidad is not None and min(visibilidad[i] for i in ids) < MIN_VISIBILIDAD: # Si uno de los puntos no es lo suficientemente visible
            medidos[clave] = None
        
        else:
            medidos[clave] = teta(*puntos[ids])
    
    return medidos

def puntos_fuera_de_imagen(puntos, ancho, alto):
    """
    Indices de los puntos (en píxeles) que quedan fuera del encuadre
    """
    margen_x, margen_y = MARGEN_ENCUADRE * ancho, MARGEN_ENCUADRE * alto
    return {i for i, (x, y) in enumerate(puntos)
            if not (margen_x <= x <= ancho - margen_x and margen_y <= y <= alto - margen_y)}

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

def dibujar_esqueleto(frame, landmarks, visibilidad, medidos=None, comparacion = None, colores_angulo=None, umbral=MIN_VISIBILIDAD):
    """
    Devuelve una COPIA del frame con huesos, puntos y (opcional) ángulos dibujados, como rtmlib.draw_skeleton.
    Los puntos con visibilidad < umbral o NaN no se dibujan. colores_angulo: {clave_angulo: color BGR}.
    """
    imagen = frame.copy()
    landmarks = np.asarray(landmarks, dtype=np.float64)
    visibles = (np.asarray(visibilidad) >= umbral) & np.isfinite(landmarks).all(axis=1)
    puntos = [tuple(int(round(c)) for c in p) if v else None for p, v in zip(landmarks, visibles)]
    colores_angulo = colores_angulo or {}

    for i, j in CONEXIONES:  # huesos
        if visibles[i] and visibles[j]:
            cv2.line(imagen, puntos[i], puntos[j], COLOR_HUESO, 2, cv2.LINE_AA)

    for p in puntos:  # vértices
        if p is not None:
            cv2.circle(imagen, p, 4, COLOR_PUNTO_PREDETERMINADO, -1, cv2.LINE_AA)

    color_por_angulo, color_por_vertice = colores_comparacion(comparacion)
    for i, punto in enumerate(puntos): # Dibuja cada vértice
        if visibles[i]:
            cv2.circle(frame, punto, 4, color_por_vertice.get(i, COLOR_PUNTO_PREDETERMINADO), -1)

    if medidos is None:
        return

    for vertice, lineas in etiquetas_vertices(medidos).items():
        if visibles[vertice]:
            x, y = puntos[vertice]
            for n, (clave, texto) in enumerate(lineas):
                escribir(imagen, texto, x + 8, y - 6 + 16 * n, color_por_angulo.get(clave, COLOR_TEXTO))
    return imagen

def colores_comparacion(comparacion):
    """
    Devuelve una tupla de color del ángulo y del vértice. En los casos donde se calculan dos agnulos en el mismo
    vertice se deja el pero color para no ocultar el fallo.
    """
    por_angulo, por_vertice = {}, {}

    if not comparacion:
        return por_angulo, por_vertice

    for clave, d in comparacion["detalle"].items():
        color = color_angulo(d["error"], d["tol"])
        por_angulo[clave] = color
        vertice = indice(ANGULOS["angulos"][clave]["puntos"][1]) # Accede al punto de cálculo del vértice "clave"
        
        if vertice not in por_vertice or GRAVEDAD[color] > GRAVEDAD[por_vertice[vertice]]: # Aquí se empeora el estado si existe otro angulo peor
            por_vertice[vertice] = color

    return por_angulo, por_vertice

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