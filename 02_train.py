# Libreria Ultralytics que contiene la implementacion de YOLO
from ultralytics import YOLO

def main():

    # Cargamos el modelo preentrenado yolo11n (nano, el mas ligero)
    model = YOLO("yolo11n.pt")

    # Entrenamos el modelo con nuestro dataset
    results = model.train(
        data = "ppe-detection-public-1/data.yaml",  # Ruta al archivo de configuracion del dataset
        epochs = 50,       # Numero de veces que el modelo vera todo el dataset
        imgsz = 640,       # Tamaño al que se redimensionan las imagenes
        batch = 16,        # Cantidad de imagenes que procesa a la vez
        name = "mineria_v1", # Nombre de la carpeta donde se guardan los resultados
        patience = 10,     # Si no mejora en 10 epochs, detiene el entrenamiento
        device = 0,        # Usa la GPU (0 = primera GPU)
        workers = 0,       # Hilos para cargar datos (0 para evitar errores en Windows)
    )

    print("\n" + "="*50)
    print("Entrenamiento finalizado. Resultados:")


if __name__ == "__main__":
    main()
