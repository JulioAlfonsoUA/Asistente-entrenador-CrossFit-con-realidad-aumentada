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
from config import rx, ry, sigma_v, MIN_VISIBILIDAD, MAX_PREDICCIONES, MAX_HUECO, MAX_AUSENCIA, HUESOS, IDX, VERTICES_CLAVE, NOMBRES, UNIONES
from utils import q, indice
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


class FiltroHuesos:

    def __init__(self, puntos : np.ndarray, visibilidad : np.ndarray) -> None:
        self.puntos = puntos
        self.visibilidad = visibilidad

    @staticmethod
    def _hueso_falso(longitud : int, nombre : str, escala_tronco : float) -> bool:
        return longitud / escala_tronco > HUESOS["hueso"][nombre] * HUESOS["extra"][nombre]

    def _distancia_hueso(self, indice_clave : int, vertices : dict) -> dict[str, float]:
        huesos = {}

        for vertice, hueso in vertices.items():
            indice_vertice = indice(vertice)

            huesos[hueso] = np.linalg.norm(self.puntos[indice_clave] - self.puntos[indice_vertice])

        return huesos

    def _escoger_escala(self) -> float:
        medible = (self.visibilidad >= MIN_VISIBILIDAD)
        candidatos = []

        for i in np.flatnonzero(medible):
            nombre = NOMBRES[i]
            if nombre not in ["cadera_izq", "cadera_der", "hombro_izq", "hombro_der"]:
                continue

            huesos = self._distancia_hueso(indice(i), VERTICES_CLAVE[nombre])
            for vecino, hueso in VERTICES_CLAVE[nombre].items():
                if hueso in ["tronco", "ancho_hombros", "ancho_caderas"] and medible[indice(vecino)]:
                    candidatos.append(huesos[hueso] / HUESOS["hueso"][hueso])


        return max(candidatos) if candidatos else None

    def revisar_esqueleto(self) -> tuple[np.ndarray, np.ndarray]:
        escala = self._escoger_escala()
        if not escala:
            return self.visibilidad

        puntos_validos = {nombre : True for nombre in NOMBRES}
        faltas = UNIONES.copy()

        for i in range(len(self.visibilidad)):
            nombre = NOMBRES[i]
            if nombre not in VERTICES_CLAVE or self.visibilidad[i] < MIN_VISIBILIDAD:
                continue

            huesos = self._distancia_hueso(i, VERTICES_CLAVE[nombre])
            huesos_invalidos = {hueso : self._hueso_falso(longitud, hueso, escala) for hueso, longitud in huesos.items()}

            if all(huesos_invalidos.values()): # Si todos los huesos que conecta este vertice clave están mal -> el vértice está mal / desconectado
                puntos_validos[nombre] = False

            # Buscamos qué vertice seguramente esté mal
            for vecino, hueso in VERTICES_CLAVE[nombre].items():
                if huesos_invalidos[hueso]:
                    faltas[vecino] -= 1

                if faltas[vecino] <= 0:
                    puntos_validos[vecino] = False

        vertices_no_visibles = [IDX[vertice] for vertice, valido in puntos_validos.items() if not valido]
        self.visibilidad[vertices_no_visibles] = 0.0

        return self.visibilidad


class FiltroEsqueleto:

    def __init__(self, n_puntos : int = 26) -> None:
        self.n_puntos = n_puntos
        self.reiniciar()

    def reiniciar(self) -> None:
        self.filtros : list[FiltroKalman | None] = [None] * self.n_puntos
        self.n_pred : list[int] = [0] * self.n_puntos # Predicciones sin medida
        self.t_ultimo : float | None = None

    def actualizar(self, puntos : np.ndarray, visibilidad : np.ndarray, t : float) -> np.ndarray:
        visibilidad = FiltroHuesos(puntos, visibilidad).revisar_esqueleto() # Modifica la visibilidad de los puntos según la longitud de los huesos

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
            if vis >= MIN_VISIBILIDAD: # Solo corregir si la medida es visible
                filtro.corregir(y)
                self.n_pred[i] = 0
                salida[i] = filtro.x_posteriori[:2]
            
            else:
                self.n_pred[i] += 1
                if self.n_pred[i] > MAX_PREDICCIONES: # Si hay demasiadas predicciones en ese punto sin corregir, se borra el filtro
                    self.filtros[i] = None
                    continue
        
        return salida

    def normalizar_visibilidad(self, filtrado : np.ndarray, visibilidad : np.ndarray) -> np.ndarray:
        visibilidad[np.isnan(filtrado[:, 0])] = 0.0 # puntos perdidos por el filtro. No visibles
        visibilidad = np.clip(visibilidad, 0.0, 1.0)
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