"""
Variables globales (ya sea configuraciones, variables matemáticas, etc)
"""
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

UMBRAL_MAHALANOBIS = 13.82 # 95% de confiaza con 2 grados de libertad (x,y)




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

NOMBRES_EN_PANTALLA = {"rodilla", "cadera", "tobillo", "hombro", "codo"} # Nombre de los vertices que nos interesaba analizar durante el desarrollo

MODEL_PATH = "models/pose_landmarker_full.task" # Por el momento solo está Mediapipe
CAMERA_INDEX = 0 # 1 si no te funciona el predeterminado

MAX_AUSENCIA = 2
MAX_HUECO = 2

MIN_VISIBILIDAD = 0.4 # minima visibilidad para considrerar le punto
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

UMBRAL_ERROR = None
FILTRO_ACTIVO = True # False para ver el esqueleto "crudo" de MediaPipe y comparar