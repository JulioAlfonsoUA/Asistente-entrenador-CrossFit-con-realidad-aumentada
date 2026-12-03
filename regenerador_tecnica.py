"""
Genera el JSON de esqueletos de cada vídeo de videos/ y muestra un resumen para revisarlo.
Uso:  python regenerador_tecnica.py [snatch ...] [--nuevo] [--revision] [--modo=lightweight]
"""
import sys
from pathlib import Path
import numpy as np
from registrador_tecnica import crear_modelo, registrar_tecnica_desde_video
from config import NOMBRES, MIN_VISIBILIDAD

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


def regenerar(video, modelo, modo, nuevo=False, revision=False):
    """
    Genera el JSON de un vídeo. Si ya existe no lo repite (es lento) salvo con --nuevo.
    """
    ruta_json = Path("jason") / "tecnicas" / f"{video.stem}.json"
    if ruta_json.exists() and not nuevo:
        return f"{ruta_json} ya existe (usa --nuevo para repetirlo)"

    config = CONFIG_TECNICAS.get(video.stem, {})
    ruta_revision = Path("revision") / f"{video.stem}_esqueleto.mp4" if revision else None

    try:
        contenido = registrar_tecnica_desde_video(
            ruta_video=video,
            ruta_salida_json=ruta_json,
            nombre_tecnica=video.stem,
            modelo=modelo,
            modo=modo,
            tramos=config.get("tramos"),
            ruta_revision=ruta_revision,
        )
    except ValueError as e:
        return f"ERROR {video}: {e}"

    aviso = "  <-- sin tramos en CONFIG_TECNICAS: vídeo entero como vista 'desconocida'" if "tramos" not in config else ""
    extra = f"\n    revisión: {ruta_revision}" if ruta_revision else ""
    return f"NUEVA {ruta_json} <- {video}{aviso}\n" + resumen(contenido) + extra


def main(tecnicas=None, nuevo=False, revision=False, modo="performance"):
    videos = sorted(p for p in Path("videos").glob("*") if p.suffix.lower() in EXTENSIONES)
    if tecnicas:
        videos = [v for v in videos if v.stem in tecnicas]
        for falta in set(tecnicas) - {v.stem for v in videos}:
            print(f"No existe ningún vídeo videos/{falta}{{{','.join(EXTENSIONES)}}}")

    if not videos:
        print("No hay vídeos que procesar")
        return

    modelo, dispositivo = crear_modelo(modo)
    print(f"RTMPose BodyWithFeet ({modo}) en {dispositivo}")

    for video in videos:
        print(regenerar(video, modelo, modo, nuevo=nuevo, revision=revision))


if __name__ == "__main__":
    argumentos = sys.argv[1:]
    modo = next((a.split("=", 1)[1] for a in argumentos if a.startswith("--modo=")), "performance")
    main([a for a in argumentos if not a.startswith("--")], nuevo="--nuevo" in argumentos,
         revision="--revision" in argumentos, modo=modo) # Puedes indicarle por argumentos exactamente qué vídeos quieres procesar