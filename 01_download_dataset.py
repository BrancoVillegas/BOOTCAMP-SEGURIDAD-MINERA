# Libreria para conectarnos a Roboflow y descargar datasets
from roboflow import Roboflow

# Nos autenticamos con nuestra API key de Roboflow
rf = Roboflow(api_key="q8wPx2RVp8O2ko0ydZoL")

# Accedemos al workspace y al proyecto de deteccion de EPP
project = rf.workspace("brancos-workspace").project("ppe-detection-public-6afb1")

# Seleccionamos la version 1 del dataset
version = project.version(1)

# Descargamos el dataset en formato YOLOv11 (crea carpeta con images/ y labels/)
dataset = version.download("yolov11")



#c:\Users\HolaM\Downloads\prueba.mp4
#pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128 --force-reinstall 