# Libreria Ultralytics para cargar y usar modelos YOLO
from ultralytics import YOLO

import cv2
import os

# Cargamos el mejor modelo que se genero durante el entrenamiento
model = YOLO("runs/detect/mineria_v1/weights/best.pt")


def predict_video(video_path):

    # Ejecutamos la prediccion sobre el video
    results = model.predict(
        source = video_path,       # Ruta del video a analizar
        conf = 0.7,                # Confianza minima para considerar una deteccion (50%)
        iou = 0.45,                # Umbral de IoU para eliminar detecciones duplicadas
        save = True,               # Guarda el video con las detecciones dibujadas
        show = True,               # Muestra el video en pantalla mientras procesa
        name = "predicciones_video", # Nombre de la carpeta de salida
        stream = True,             # Procesa frame por frame (ahorra memoria)
    )

    # Iteramos sobre cada frame del video
    for r in results:
        n_detections = len(r.boxes)  # Cantidad de objetos detectados en el frame
        if n_detections > 0:
            print(f"Frame {r.path} - Detecciones: {n_detections}")

    print("\nPredicciones guardadas en: runs/detect/predicciones_video/")


if __name__ == "__main__":
    # Ejecutamos la prediccion sobre nuestro video de prueba
    predict_video("prueba.mp4")
