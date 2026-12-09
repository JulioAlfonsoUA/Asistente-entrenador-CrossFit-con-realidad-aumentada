"""
Archivo donde concluye todo el trabajo sobre el análisis de la técnica del usuario. Captura, ya sea un video o la cámara del dipositivo,
el usuario con su esqueleto -> se filtra -> se evalúa con la técnica correspondiente y colorea los vertices que peor lo han hecho.
Si es un vídeo, se guarda el vídeo anotado y un JSON con el resultado de cada comparación (trazabilidad).

Uso:  python main.py snatch                          (cámara)
      python main.py snatch --video=videos/mio.mp4   (vídeo)
"""
import sys
import time
import cv2
import numpy as np
from datetime import datetime
from pathlib import Path
from config import CAMERA_INDEX, ANGULOS, PERIODO_COMPARACION
from utils import crear_modelo, extraer_puntos, medir_angulos, dibujar_esqueleto, escribir, json_legible
from tecnica import comparar_tecnica
from FiltroKalman import FiltroEsqueleto


def abrir_salidas(ruta_video : Path, tecnica : str, fps : float, ancho : int, alto : int):
    """
    Prepara el vídeo anotado y la ruta del JSON de resultados. El nombre lleva vídeo, técnica y fecha para no pisar análisis anteriores.
    """
    carpeta = Path("revision/main")
    carpeta.mkdir(parents=True, exist_ok=True)
    base = carpeta / f"{ruta_video.stem}_{tecnica}_{datetime.now():%Y%m%d_%H%M%S}"
    escritor = cv2.VideoWriter(str(base.with_suffix(".mp4")), cv2.VideoWriter_fourcc(*"mp4v"), fps or 30, (ancho, alto))
    return escritor, base.with_suffix(".json")

def resumen_comparacion(t : float, comparacion : dict) -> dict:
    """
    Lo que se guarda de cada comparación en el JSON de trazabilidad.
    """
    return {
        "t": round(t, 3),
        "detectado": comparacion["detectado"],
        "nota": None if comparacion["nota"] is None else round(comparacion["nota"], 1),
        "cobertura": None if comparacion["cobertura"] is None else round(comparacion["cobertura"], 2),
        "instante": comparacion.get("instante", {}),
        "vista": comparacion.get("vista", {}),
        "detalle": comparacion.get("detalle", {}), # ángulo detectado, objetivo, error y nota de cada vértice
        "avisos": comparacion["avisos"],
    }

def escribir_marcador(frame, t : float, comparacion : dict | None) -> None:
    """
    Nota y avisos arriba a la izquierda.
    """
    if comparacion is None:
        return
    nota = "--" if comparacion["nota"] is None else f"{comparacion['nota']:.0f}"
    escribir(frame, f"t={t:.2f}s  nota {nota}  {'OK' if comparacion['detectado'] else 'NO DETECTADO'}", 10, 25)
    for n, aviso in enumerate(comparacion["avisos"][:2]):
        escribir(frame, aviso, 10, 45 + 20 * n)

def main(tecnica : str, ruta_video : str | None = None, mostrar : bool = True, modelo=None) -> None:
    ruta_tecnica = Path("jason") / "plantillas" / f"{tecnica}.json"
    if not ruta_tecnica.exists():
        print(f"No existe la plantilla {ruta_tecnica}")
        return

    es_video = ruta_video is not None
    cap = cv2.VideoCapture(str(ruta_video) if es_video else CAMERA_INDEX)
    if not cap.isOpened():
        print("No se pudo abrir", ruta_video if es_video else f"la cámara {CAMERA_INDEX}")
        return

    if modelo is None:
        modelo, dispositivo = crear_modelo("lightweight")
        print(f"RTMPose lightweight en {dispositivo}")

    filtro = FiltroEsqueleto()
    escritor, ruta_json, resultados = None, None, []
    comparacion, t_comparacion = None, -np.inf
    t0 = time.monotonic()
    if mostrar:
        cv2.namedWindow("Esqueleto", cv2.WINDOW_NORMAL)

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break

            if es_video:
                t = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000 # tiempo del vídeo: el filtro necesita el dt real aunque el análisis vaya más lento
            else:
                frame = cv2.flip(frame, 1) # efecto espejo solo para la cámara
                t = time.monotonic() - t0
            alto, ancho = frame.shape[:2]

            if es_video and escritor is None:
                escritor, ruta_json = abrir_salidas(Path(ruta_video), tecnica, cap.get(cv2.CAP_PROP_FPS), ancho, alto)

            keypoints, scores = modelo(frame)
            persona = int(np.argmax(scores.mean(axis=1))) # la persona con mayor confianza
            puntos, visibilidad = extraer_puntos(keypoints[persona], scores[persona])
            filtrado, visibilidad = filtro.actualizar(puntos, visibilidad, t)
            medidos = medir_angulos(filtrado, ANGULOS, visibilidad)

            if t - t_comparacion >= PERIODO_COMPARACION: # comparar es lento: cada PERIODO_COMPARACION s
                comparacion = comparar_tecnica(np.nan_to_num(filtrado), visibilidad, ruta_tecnica, ancho, alto)
                t_comparacion = t
                if es_video:
                    resultados.append(resumen_comparacion(t, comparacion))

            dibujo = dibujar_esqueleto(frame, filtrado, visibilidad, medidos, comparacion)
            escribir_marcador(dibujo, t, comparacion)

            if escritor is not None:
                escritor.write(dibujo)
            if mostrar:
                cv2.imshow("Esqueleto", dibujo)
                if (cv2.waitKey(1) & 0xFF) in (27, ord("q")): # Salir con Esc o "q"
                    break
    finally:
        cap.release()
        if escritor is not None:
            escritor.release()
        if mostrar:
            cv2.destroyAllWindows()

    if ruta_json is not None:
        notas = [r["nota"] for r in resultados if r["nota"] is not None]
        ruta_json.write_text(json_legible({
            "tecnica": tecnica,
            "video": str(ruta_video),
            "plantilla": str(ruta_tecnica),
            "fecha": datetime.now().isoformat(timespec="seconds"),
            "periodo_comparacion_s": PERIODO_COMPARACION,
            "nota_media": round(float(np.mean(notas)), 1) if notas else None,
            "comparaciones": resultados,
        }), encoding="utf-8")
        print(f"Guardado {ruta_json.with_suffix('.mp4')} y {ruta_json}")


if __name__ == "__main__":
    argumentos = sys.argv[1:]
    nombres = [a for a in argumentos if not a.startswith("--")]
    video = next((a.split("=", 1)[1] for a in argumentos if a.startswith("--video=")), None)
    if not nombres:
        print("Indica la técnica, p. ej.:  python main.py snatch --video=videos/mio.mp4")
    else:
        main(nombres[0], video, mostrar="--sin-ventana" not in argumentos)