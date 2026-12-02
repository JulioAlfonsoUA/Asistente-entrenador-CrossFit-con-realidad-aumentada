"""
Diagnóstico de rendimiento de RTMPose (rtmlib) con la webcam.
No modifica nada del proyecto: solo mide y lo imprime por pantalla.
Uso: python diagnostico_rendimiento.py
"""
import time
import cv2
import onnxruntime
from rtmlib import BodyWithFeet, PoseTracker

CAMERA_INDEX = 0
N = 30  # fotogramas medidos en cada prueba

print("Versión de onnxruntime:", onnxruntime.__version__)
print("Proveedores disponibles:", onnxruntime.get_available_providers())

cap = cv2.VideoCapture(CAMERA_INDEX)
if not cap.isOpened():
    raise SystemExit("No se pudo abrir la cámara")


def leer():
    ok, frame = cap.read()
    if not ok:
        raise SystemExit("No se pudo leer un frame de la cámara")
    return frame


# 1) Solo la cámara, sin modelo
for _ in range(10):
    leer()
t0 = time.perf_counter()
for _ in range(N * 2):
    frame = leer()
fps_camara = N * 2 / (time.perf_counter() - t0)
print(f"\n[Cámara sola] {fps_camara:.1f} FPS | resolución {frame.shape[1]}x{frame.shape[0]}")

dispositivo = "cuda" if "CUDAExecutionProvider" in onnxruntime.get_available_providers() else "cpu"
print("Dispositivo pedido a rtmlib:", dispositivo)

# 2) Detector y esqueleto por separado, en los dos modos
for modo in ("lightweight", "balanced"):
    modelo = BodyWithFeet(mode=modo, backend="onnxruntime", device=dispositivo)
    print(f"\n[{modo}] proveedor REAL del detector: {modelo.det_model.session.get_providers()[0]}"
          f" | del esqueleto: {modelo.pose_model.session.get_providers()[0]}")

    for _ in range(5):  # calentamiento (la primera inferencia siempre es más lenta)
        modelo(leer())

    t_det = t_pose = 0.0
    for _ in range(N):
        frame = leer()
        a = time.perf_counter()
        cajas = modelo.det_model(frame)
        b = time.perf_counter()
        modelo.pose_model(frame, bboxes=cajas)
        c = time.perf_counter()
        t_det += b - a
        t_pose += c - b
    print(f"  detector {t_det / N * 1000:.0f} ms + esqueleto {t_pose / N * 1000:.0f} ms"
          f" -> {N / (t_det + t_pose):.1f} FPS solo del modelo")

# 3) PoseTracker: el detector solo cada N fotogramas
for frecuencia in (1, 10):
    tracker = PoseTracker(BodyWithFeet, det_frequency=frecuencia, mode="lightweight",
                          backend="onnxruntime", device=dispositivo)
    for _ in range(5):
        tracker(leer())
    t0 = time.perf_counter()
    for _ in range(N):
        tracker(leer())
    print(f"\n[PoseTracker lightweight, detector cada {frecuencia} frames]"
          f" {N / (time.perf_counter() - t0):.1f} FPS (incluye la cámara)")

cap.release()