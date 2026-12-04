"""
Codigo destinado al diseño manual del Filtro de Kalman. Se emplea como suavizador frente a las turbulencias del 
esqueleto. Contiene como vector de estado del sistema tanto cada coordenada del plano (x,y) como su grado de 
variación (dx, dy).

Comparará la nueva medición de los puntos del esquelto con los puntos estimados del modelo según su posición y
velocidades anteriores.

A pesar de que existan librerías que apliquen dicho filtro, preferimos diseñarlo por nosotros mismos para demostrar
nuestro conocimeinto del tema y evitar desaprovechar la oportunidad de aplicar cosas aprendidas en otras asignaturas.
"""

import numpy as np
from config import MAX_RECHAZOS, V_LIM, rx, ry, sigma_v, MIN_VISIBILIDAD, MAX_PREDICCIONES, MAX_HUECO, MAX_AUSENCIA, UMBRAL_MAHALANOBIS, NOMBRES
from utils import q
from collections import defaultdict

class FiltroKalman():

    def __init__(self, y : np.array) -> None:
        self.x_posteriori = np.concatenate([np.asarray(y, dtype=np.float64), np.zeros(2)])
        self._preparacion_matrices()

    def _preparacion_matrices(self) -> None:
        # F se construye en la predicción porque los FPS pueden variar
        # Q se calcula según el ejercicio seleccionado (pasado por parámetros)
        self.H = np.array([ 
            [1, 0, 0, 0],
            [0, 1, 0, 0]
        ])
        self.R = np.diag([rx, ry]) # Faltan las constantes definidas del error de cada coordenada
        self.P_posteriori = np.block([
            [self.R, np.zeros((2, 2))],
            [np.zeros((2, 2)), sigma_v**2 * np.eye(2)] # Calcular sigma_v COMO SEA
        ])

    def predecir(self, dt : float, q_valor : float) -> None:
        # Creación de matrices temporales
        I2 = np.eye(2)
        self.F = np.block([
            [I2, dt * I2],
            [np.zeros((2,2)), I2]
        ])
        # Este es el modelo de ruido blanco continuo de aceleración
        self.Q = q_valor * np.block([
            [dt**3/3 * I2, dt**2/2 * I2],
            [dt**2/2 * I2, dt * I2]
        ])

        # Paso de predicción (Tiempo)
        self.x_priori = self.F @ self.x_posteriori
        self.P_priori = self.F @ self.P_posteriori @ self.F.T + self.Q

        # Se asume temporalmente que la predicción es correcta hasta que se reciba una medida que la corrija
        self.x_posteriori = self.x_priori
        self.P_posteriori = self.P_priori

    def corregir(self, y : np.ndarray) -> None:
        # Paso de corrección (Medida)
        # Medición
        self.v = y - self.H @ self.x_priori
        self.S = self.H @ self.P_priori @ self.H.T + self.R

        # Ganancia de Kalman
        self.K = self.P_priori @ self.H.T @ np.linalg.inv(self.S)

        # Corrección
        self.x_posteriori = self.x_priori + self.K @ self.v
        self.P_posteriori = (np.eye(4) - self.K @ self.H) @ self.P_priori

class FiltroEsqueleto:

    def __init__(self, n_puntos : int = 26) -> None:
        self.n_puntos = n_puntos
        self.reiniciar()

    def reiniciar(self) -> None:
        self.filtros : list[FiltroKalman | None] = [None] * self.n_puntos
        self.n_pred : list[int] = [0] * self.n_puntos # Predicciones sin medida
        self.t_ultimo : float | None = None

    def _velocidad_razonable(self, velocidades : np.ndarray) -> bool:
        return all(np.linalg.norm(vel) < V_LIM for vel in velocidades)

    def actualizar(self, puntos : np.ndarray, visibilidad : np.ndarray, t : float) -> np.ndarray:
        if self.t_ultimo is None or t - self.t_ultimo > MAX_HUECO: # Si ha pasado demasiado tiempo, se reinicia el estado
            self.reiniciar()

        dt = 0.0 if self.t_ultimo is None else t - self.t_ultimo
        self.t_ultimo = t

        salida = np.full((len(self.filtros), 2), np.nan) # np.nan es un punto perdido
        for i, (y, vis) in enumerate(zip(puntos, visibilidad)):
            filtro = self.filtros[i]

            if filtro is None: # Si no existe un filtro para este punto
                if vis >= MIN_VISIBILIDAD: # Y es visible
                    self.filtros[i] = FiltroKalman(y)
                    self.n_pred[i] = 0
                    salida[i] = y
                continue

            filtro.predecir(dt, q(np.linalg.norm(filtro.x_posteriori[2:]))) # la función q recibe la velocidad global
            if vis >= MIN_VISIBILIDAD and self._velocidad_razonable(filtro.x_priori[2:]): # Solo corregir si la medida es fiable o visible
                filtro.corregir(y)
                self.n_pred[i] = 0
                salida[i] = filtro.x_posteriori[:2]
            else:
                if vis >= MIN_VISIBILIDAD: # Si el punto no es visible, se considera perdido y se descarta el filtro
                    print("Punto perdido por velocidad:", NOMBRES[i], filtro.x_posteriori[:], vis)
                    print(f"y={y}  pred={filtro.H @ filtro.x_priori}  vel={filtro.x_priori[2:]}  dt={dt:.3f}")
                    print()
                self.n_pred[i] += 1
                if self.n_pred[i] > MAX_PREDICCIONES: # Si hay demasiadas predicciones en ese punto sin corregir, se borra el filtro
                    self.filtros[i] = None
                    continue
        
        return salida

    def normalizar_visibilidad(self, filtrado : np.ndarray, visibilidad : np.ndarray) -> np.ndarray:
        visibilidad[np.isnan(filtrado[:, 0])] = 0.0 # puntos perdidos por el filtro. No visibles
        np.clip(visibilidad, 0.0, 1.0)
        return visibilidad
class GestorFiltros:

    def __init__(self):
        self.bancos_filtros : dict[int, FiltroEsqueleto] = defaultdict(FiltroEsqueleto)

    def actualizar(self, id_trackeo : int, puntos : np.ndarray, visibilidad : np.ndarray, t : float, q : float) -> np.ndarray:
        return self.bancos_filtros[id_trackeo].actualizar(puntos, visibilidad, t, q)

    def limpiar(self, t : float) -> None:
        for tracker_id, filtro in list(self.bancos_filtros.items()):
            if filtro.t_ultimo is None or t - filtro.t_ultimo > MAX_AUSENCIA :
                del self.bancos_filtros[tracker_id]