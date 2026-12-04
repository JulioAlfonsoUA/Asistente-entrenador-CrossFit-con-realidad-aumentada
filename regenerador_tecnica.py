"""
Crea todo el json de uno o varios videos. Es el archivo padre de registrador_tecnica.py
Es, en esencia, la repetición de los usos del archivo hijo a lo largo del video, además de
mayores comodidades por comando
"""

from config import EXTENSIONES, CONFIG_TECNICAS, MIN_VISIBILIDAD, NOMBRES
from registrador_tecnica import registrar_tecnica_con_video
from utils import crear_modelo
from pathlib import Path
import numpy as np
import sys

def main(tecnicas : str = None, nuevo : bool = False, revision : bool = False, modo : str = "performance") -> None:
    videos = sorted(video for video in Path("videos").glob("*") if video.suffix.lower() in EXTENSIONES)

    if tecnicas:
        videos = [video for video in videos if video.stem in tecnicas]

    if not videos:
        print("watafak, no hay videos :v")
        return

    modelo, dispositivo = crear_modelo(modo)
    print(f"RTMpose BodyWithFeet con modo {modo} en {dispositivo}")

    for video in videos:
        print(regenerar(video, modelo, modo, nuevo, revision))

def regenerar(video, modelo, modo : str, nuevo : bool = False, revision : bool = False) -> str:
    ruta_json = Path("jason") / "tecnicas" / f"{video.stem}.json"
    if ruta_json.exists() and not nuevo:
        return f"{ruta_json} ya existe"

    config = CONFIG_TECNICAS.get(video.stem, {})
    ruta_revision = Path("revision") / f"{video.stem}_esqueleto.mp4" if revision else None

    try:
        contenido = registrar_tecnica_con_video(
            ruta_revision=ruta_revision,
            ruta_video=video,
            nombre_tecnica=video.stem,
            modelo=modelo,
            modo=modo,
            tramos=config.get("tramos"),
            ruta_json_resultante=ruta_json
        )

    except ValueError as e:
        return f"Error en {video}: {e}"

    return f"Nueva {ruta_json} del video {video}\n" + resumen(contenido)

def resumen(contenido):
    """
    Resumen por tramo para revisarlo a ojo: fotogramas, confianza y puntos poco fiables.
    """
    lineas = []
    for tramo in contenido["tramos"]:
        frames = tramo["frames"]
        if not frames:
            lineas.append(f"    {tramo['vista']:<8} {tramo['inicio']}-{tramo['fin']} s: SIN FOTOGRAMAS, revisad los tiempos")
            continue

        scores = np.array([f["score"] for f in frames]) # (F, 26)
        fiables = (scores >= MIN_VISIBILIDAD).mean(axis=0)
        flojos = [f"{NOMBRES[i]} {100 * fiables[i]:.0f}%" for i in np.argsort(fiables)[:4] if fiables[i] < 0.9]
        lineas.append(
            f"    {tramo['vista']:<8} {frames[0]['t']:.1f}-{frames[-1]['t']:.1f} s  {len(frames)} frames  "
            f"score mediano {np.median(scores):.2f}" + (f"  | puntos < {MIN_VISIBILIDAD}: " + ", ".join(flojos) if flojos else "")
        )
    return "\n".join(lineas)

if __name__ == "__main__":
    argumentos = sys.argv[1:]
    modo = next((a.split("=", 1)[1] for a in argumentos if a.startswith("--modo=")), "performance")
    main([a for a in argumentos if not a.startswith("--")], nuevo="--nuevo" in argumentos,
            revision="--revision" in argumentos, modo=modo) # Puedes indicarle por argumentos exactamente qué vídeos quieres procesar