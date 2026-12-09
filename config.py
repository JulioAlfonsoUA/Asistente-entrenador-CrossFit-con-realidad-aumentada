"""
Variables globales (ya sea configuraciones, variables matemáticas, etc)
"""
from rtmlib.visualization.skeleton import halpe26

#  _________________________________
# |                                 |
# |Constantes empíricas matemáticas |
# |_________________________________|

# Rudio esqueleto por cada eje
rx, ry = 15.0, 15.0 # px²

# Incertidumbre en el primer fotograma (hecha a mano)
sigma_v = 1400 #px/s

Q_MIN = 0.1
BETA = 4




#  _________________________________
# |                                 |
# |Variables globales               |
# |_________________________________|

# Nombres de los 33 landmarks de MediaPipe Pose. El índice de la lista corresponde al índice del landmark
NOMBRES = [
    "nariz", "ojo_izq", "ojo_der", "oreja_izq", "oreja_der",
    "hombro_izq", "hombro_der", "codo_izq", "codo_der", "muneca_izq", "muneca_der",
    "cadera_izq", "cadera_der", "rodilla_izq", "rodilla_der", "tobillo_izq", "tobillo_der",
    "cabeza", "cuello", "centro_cadera", "punta_pie_izq", "punta_pie_der",
    "dedo_pequeno_izq", "dedo_pequeno_der", "talon_izq", "talon_der",
]
IDX = {nombre: i for i, nombre in enumerate(NOMBRES)}

# Angulos de cada punto y los puntos que se usan para su cálculo. Estructura necesaria para coincidir con nuestros JSON
ANGULOS = {
    "angulos": {
        "rodilla_izq": {"puntos": ["cadera_izq", "rodilla_izq", "tobillo_izq"]},
        "rodilla_der": {"puntos": ["cadera_der", "rodilla_der", "tobillo_der"]},
        "cadera_izq": {"puntos": ["hombro_izq", "cadera_izq", "rodilla_izq"]},
        "cadera_der": {"puntos": ["hombro_der", "cadera_der", "rodilla_der"]},
        "codo_izq": {"puntos": ["hombro_izq", "codo_izq", "muneca_izq"]},
        "codo_der": {"puntos": ["hombro_der", "codo_der", "muneca_der"]},
        "hombro_izq": {"puntos": ["cadera_izq", "hombro_izq", "codo_izq"]},
        "hombro_der": {"puntos": ["cadera_der", "hombro_der", "codo_der"]},
        "tobillo_izq": {"puntos": ["rodilla_izq", "tobillo_izq", "punta_pie_izq"]},
        "tobillo_der": {"puntos": ["rodilla_der", "tobillo_der", "punta_pie_der"]},
        "cabeza_tronco_izq": {"puntos": ["nariz", "hombro_izq", "cadera_izq"]},
        "cabeza_tronco_der": {"puntos": ["nariz", "hombro_der", "cadera_der"]},
    }
}


ID_HALPE26 = {p["name"]: p["id"] for p in halpe26["keypoint_info"].values()}
CONEXIONES = [(ID_HALPE26[a], ID_HALPE26[b]) for a, b in (c["link"] for c in halpe26["skeleton_info"].values())]


NOMBRES_EN_PANTALLA = {"rodilla", "cadera", "tobillo", "hombro", "codo"} # Nombre de los vertices que nos interesaba analizar durante el desarrollo

MODEL_PATH = "models/pose_landmarker_full.task" # Por el momento solo está Mediapipe
CAMERA_INDEX = 0 # 1 si no te funciona el predeterminado

MAX_AUSENCIA = 2
MAX_HUECO = 2

MIN_PUNTOS = 0.3 # fracción mínima de ángulos medidos para poder evaluar
ERROR_MAXIMO = 60 # grados de error a partir de los cuales un ángulo saca un 0
UMBRAL_APROBADO = 60 # nota mínima (0-100) para considerar que se está haciendo la técnica
MIN_VISIBILIDAD = 0.5 # minima visibilidad para considrerar le punto
MIN_PRESENCIA = 0.4 # minima visibilidad para dejar de considerar el punto
MAX_PREDICCIONES = 2 # Maximas predicciones permitidas de un punto sin corregirse antes de borrar su filtro.
MAX_RECHAZOS = 5 # Maximas medidas rechazadas permitidas de un punto antes de borrar su filtro.

# BGR (por alguna razón)
COLOR_HUESO = (255, 0, 0)
COLOR_PUNTO_PREDETERMINADO = (255, 200, 120) # azul claro para los puntos que no se evaluan
COLOR_PUNTO_CORRECTO = (0, 255, 0) # verde para puntos con buen ángulo
COLOR_PUNTO_INCORRECTO = (0, 0, 255) # rojo para los puntos con mal ángulo.
COLOR_AMARILLO = (0, 255, 255) # Color amarillo xd
COLOR_TEXTO = (255, 255, 255) # Color para estos mensajes de debug

GRAVEDAD = {
    COLOR_PUNTO_CORRECTO: 0, 
    COLOR_AMARILLO: 1, 
    COLOR_PUNTO_INCORRECTO: 2
}
TOLERANCIA = 15

CAMARA_ACTIVADA = False
VIDEO_ACTIVADO = True
PERIODO_COMPARACION = 0.5

MARGEN_ENCUADRE = 0.02 # El margen de separación fuera de la imagen. Si se va, no se muestra

UMBRAL_ERROR = None
FILTRO_ACTIVO = True # False para ver el esqueleto "crudo" de MediaPipe y comparar

EXTENSIONES = (".mp4", ".mov", ".avi", ".mkv", ".webm") # Extensiones permitidas

# Tramos de cada vídeo (segundos). La clave es el nombre del fichero sin extensión.
# Lo que queda fuera de los tramos (cambios de plano) no se procesa.
CONFIG_TECNICAS = {
    "snatch": {"tramos": [
        {"vista": "frontal", "inicio": 1, "fin": 19},
        {"vista": "lateral", "inicio": 21, "fin": 43},
        {"vista": "frontal", "inicio": 45, "fin": 64},
    ]},
    "push_up": {"tramos": [
        {"vista": "frontal", "inicio": 0, "fin": 8},
        {"vista": "lateral", "inicio": 9, "fin": 17},
        {"vista": "frontal", "inicio": 18, "fin": 28}
    ]},
    "pull_up": {"tramos": [
        {"vista": "frontal", "inicio": 0, "fin": 9},
        {"vista": "lateral", "inicio": 10, "fin": 16},
        {"vista": "frontal", "inicio": 17, "fin": 26}
    ]},
    "hang_power_clean": {"tramos": [
        {"vista": "frontal", "inicio": 0, "fin": 20},
        {"vista": "lateral", "inicio": 21, "fin": 55},
        {"vista": "frontal", "inicio": 56, "fin": 61}
    ]},
    "dumbdell_snatch": {"tramos": [
        {"vista": "frontal", "inicio": 0, "fin": 15},
        {"vista": "lateral", "inicio": 15.5, "fin": 50},
        {"vista": "frontal", "inicio": 50.4, "fin": 59.6}
    ]},
    "deadlift": {"tramos": [
        {"vista": "frontal", "inicio": 0, "fin": 14.8},
        {"vista": "lateral", "inicio": 15, "fin": 44.5},
        {"vista": "frontal", "inicio": 45, "fin": 54.6}
    ]},
    "back_squat": {"tramos": [
        {"vista": "frontal", "inicio": 0, "fin": 24.8},
        {"vista": "lateral", "inicio": 25, "fin": 49.8},
        {"vista": "frontal", "inicio": 50, "fin": 60}
    ]},
    "air_squat": {"tramos": [
        {"vista": "frontal", "inicio": 1, "fin": 8},
        {"vista": "lateral", "inicio": 9, "fin": 26},
        {"vista": "frontal", "inicio": 26.8, "fin": 37.5}
    ]}
}

CONFIGURACION_PLANTILLAS = {
    "snatch": {"señal": ["muneca_izq", "muneca_der"], "invertir": False, "simetrico": True},
    "hang_power_clean": {"señal": ["muneca_izq", "muneca_der"], "invertir": False, "simetrico": True},
    "deadlift": {"señal": ["muneca_izq", "muneca_der"], "invertir": False, "simetrico": True},
    "pull_up": {"señal": ["hombro_izq", "hombro_der"], "invertir": False, "simetrico": True},
    "push_up": {"señal": ["hombro_izq", "hombro_der"], "invertir": True,  "simetrico": True},
    "back_squat": {"señal": ["cadera_izq", "cadera_der"], "invertir": True,  "simetrico": True},
    "air_squat": {"señal": ["cadera_izq", "cadera_der"], "invertir": True,  "simetrico": True},
    # "sit_up":         {"señal": ["hombro_izq", "hombro_der"], "invertir": False, "simetrico": True},
}

SUAVIZADO_S = 0.5 # ventana de la función savgol_filter
PASO_CLAVE = 0.05  # cambio de postura (en torsos) entre fotogramas clave: más pequeño = más fotogramas
PARES = [(IDX[n], IDX[n[:-4] + "_der"]) for n in NOMBRES if n.endswith("_izq")]
GRUPOS_DTW = ["cuello", "centro_cadera", "hombro", "codo", "muneca", "cadera", "rodilla"]  # alturas que se comparan

# Distancias relativas de cada hueso normalizadas con el tronco
HUESOS = {
    "hueso": {
        "tronco": 1.0,
        "ancho_hombros": 0.8,
        "ancho_caderas": 0.45,
        "muslo": 0.85,
        "gemelo": 0.85,
        "brazo": 0.65,
        "antebrazo": 0.51,
        "tobillo_punta_pie": 0.38,
        "dedo_pequeno": 0.36,
        "tobillo_talon": 0.15,
        "nariz_ojo": 0.12,
        "ojo_oreja": 0.33,
    },
    "extra": {  # factor multiplicativo del límite (más estricto cuanto más lejos del tronco)
        "tronco": 1.30,
        "ancho_hombros": 1.25,
        "ancho_caderas": 1.30,
        "muslo": 1.25,
        "gemelo": 1.12,
        "brazo": 1.25,
        "antebrazo": 1.20,
        "tobillo_punta_pie": 1.25,
        "dedo_pequeno": 1.25,
        "tobillo_talon": 2.0,
        "nariz_ojo": 1.5,
        "ojo_oreja": 1.35,
    },
}

VERTICES_CLAVE = {
    "tobillo_izq": {
        "punta_pie_izq": "tobillo_punta_pie",
        "dedo_pequeno_izq": "dedo_pequeno",
        "talon_izq": "tobillo_talon",
        "rodilla_izq": "gemelo",
    },
    "tobillo_der": {
        "punta_pie_der": "tobillo_punta_pie",
        "dedo_pequeno_der": "dedo_pequeno",
        "talon_der": "tobillo_talon",
        "rodilla_der": "gemelo",
    },
    "cadera_izq": {
        "rodilla_izq": "muslo",
        "cadera_der": "ancho_caderas",
        "hombro_izq": "tronco",
    },
    "cadera_der": {
        "rodilla_der": "muslo",
        "cadera_izq": "ancho_caderas",
        "hombro_der": "tronco",
    },
    "hombro_izq": {
        "cadera_izq": "tronco",
        "hombro_der": "ancho_hombros",
        "codo_izq": "brazo",
    },
    "hombro_der": {
        "cadera_der": "tronco",
        "hombro_izq": "ancho_hombros",
        "codo_der": "brazo",
    },
    "muneca_izq": {
        "codo_izq": "antebrazo",
    },
    "muneca_der": {
        "codo_der": "antebrazo",
    },
    "ojo_izq": {
        "nariz": "nariz_ojo",
        "oreja_izq": "ojo_oreja",
    },
    "ojo_der": {
        "nariz": "nariz_ojo",
        "oreja_der": "ojo_oreja",
    },
}

UNIONES = {  # nº de huesos comprobados que llegan a cada punto
    "nariz": 2,
    "ojo_izq": 2,
    "ojo_der": 2,
    "oreja_izq": 1,
    "oreja_der": 1,
    "hombro_izq": 3,
    "hombro_der": 3,
    "codo_izq": 2,
    "codo_der": 2,
    "muneca_izq": 1,
    "muneca_der": 1,
    "cadera_izq": 3,
    "cadera_der": 3,
    "rodilla_izq": 2,
    "rodilla_der": 2,
    "tobillo_izq": 4,
    "tobillo_der": 4,
    "punta_pie_izq": 1,
    "punta_pie_der": 1,
    "dedo_pequeno_izq": 1,
    "dedo_pequeno_der": 1,
    "talon_izq": 1,
    "talon_der": 1,
}