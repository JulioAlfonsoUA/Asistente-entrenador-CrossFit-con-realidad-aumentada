"""
Codigo destinado al diseño manual del Filtro de Kalman. Se emplea como suavizador frente a las turbulencias del 
esqueleto. Contiene como vector de estado del sistema tanto cada coordenada del plano (x,y,z) como su grado de 
variación (dx, dy, dz).

Comparará la nueva medición de los puntos del esquelto con los puntos estimados del modelo según su posición y
velocidades anteriores.

A pesar de que existan librerías que apliquen dicho filtro, preferimos diseñarlo por nosotros mismos para demostrar
nuestro conocimeinto del tema y evitar desaprovechar la oportunidad de aplicar cosas aprendidas en otras asignaturas.
"""

import numpy as np
from config import rx, ry, rz, sigma_v, MIN_VISIBILIDAD, MAX_PREDICCIONES
from utils import indice, matriz_de_putitos


class FiltroKalman():

    def __init__(self, x : np.array) -> None:
        self.x_posteriori = x
        self._preparacion_matrices()

    def _preparacion_matrices(self) -> None:
        # F se construye en la predicción porque los FPS pueden variar
        # Q se calcula según el ejercicio seleccionado (pasado por parámetros)
        self.H = np.array([ 
            [1, 0, 0, 0, 0, 0],
            [0, 1, 0, 0, 0, 0],
            [0, 0, 1, 0, 0, 0]
        ])
        self.R = np.diag([rx, ry, rz]) # Faltan las constantes definidas del error de cada coordenada
        self.P_posteriori = np.block([
            [self.R, np.zeros((3, 3))],
            [np.zeros((3, 3)), sigma_v**2 * np.eye(3)] # Calcular sigma_v COMO SEA
        ])

    def predecir(self, dt : float, q : float) -> None:
        # Creación de matrices temporales
        I3 = np.eye(3)
        self.F = np.block([
            [I3, dt * I3],
            [np.zeros((3,3)), I3]
        ])
        # Este es el modelo de ruido blanco continuo de aceleración
        self.Q = q * np.block([
            [dt**3/3 * I3, dt**2/2 * I3],
            [dt**2/2 * I3, dt * I3]
        ])

        # Paso de predicción (Tiempo)
        self.x_priori = self.F @ self.x_posteriori
        self.P_priori = self.F @ self.P_posteriori @ self.F.T + self.Q

    def corregir(self, y : np.ndarray) -> None:
        # Paso de corrección (Medida)
        # Medición
        self.v = y - self.H @ self.x_priori
        self.S = self.H @ self.P_priori @ self.H.T + self.R

        # Ganancia de Kalman
        self.K = self.P_priori @ self.H.T @ np.linalg.inv(self.S)

        # Corrección
        self.x_posteriori = self.x_priori + self.K @ self.v
        self.P_posteriori = (np.eye(6) - self.K @ self.H) @ self.P_priori

class FiltroEsqueleto:

    def __init__(self, n_puntos : int = 33) -> None:
        self.filtros : list[FiltroKalman | None] = [None] * 33
        self.n_pred = [0] * n_puntos # Predicciones sin medida

    def actualizar(self, esqueleto, dt : float, q : float) -> np.ndarray:
        medidas, visibilidad = matriz_de_putitos(esqueleto)
        salida = np.full((len(self.filtros), 3), np.nan)

        for i, (y, vis) in enumerate(zip(medidas, visibilidad)):
            filtro = self.filtros[i]

            if filtro is None: # Si no existe un filtro para este punto
                if vis > MIN_VISIBILIDAD: # Y es visible
                    self.filtros[i] = FiltroKalman(y)
                    self.n_pred[i] = 0
                    salida[i] = y
                continue

            filtro.predecir(dt, q)
            if vis > MIN_VISIBILIDAD: # Solo corregir si la medida es fiable
                filtro.corregir(y)
                self.n_pred[i] = 0

            else:
                self.n_pred[i] += 1
                if self.n_pred[i] > MAX_PREDICCIONES: # Si hay demasiadas predicciones en ese punto sin corregir, se borra el filtro
                    self.filtros[i] = None
                    continue

            salida[i] = filtro.x_posteriori[:3]
        
        return salida

