# FaceLab - Reconocimiento Facial (CNN + TensorFlow Serving + CI/CD + Flutter)

Implementación completa del ejercicio **FaceLab** (*Intro Deep Learning - Sesión 4*), entrenando una red neuronal convolucional (CNN) en **TensorFlow / Keras** para clasificar rostros en escala de grises (`150x150x1`) entre cinco personas:

| Índice | Persona | Imágenes en dataset |
| :---: | :--- | :---: |
| `0` | **Alessandro** | 560 |
| `1` | **Fernanda** | 466 |
| `2` | **Iris** | 427 |
| `3` | **Mauricio** | 543 |
| `4` | **Roberto** | 501 |

---

## Estructura del Proyecto

```text
FaceLab/
├── dataset-face-lab/              # Dataset de rostros 150x150 (Alessandro y Mauricio)
├── faces-model/1/                 # Modelo entrenado y exportado en formato TensorFlow SavedModel
├── graphs/                        # Logs y grafo generados para TensorBoard
├── Entrenamiento.py               # Entrenamiento de la CNN y exportación a SavedModel
├── PruebaModelo.py                # Prueba local del SavedModel (imágenes o cámara web en vivo)
├── AlmacenarRostros.py            # Utilidad OpenCV para capturar nuevos rostros 150x150
├── PrepararRostros.py             # Recorta rostros 150x150 desde fotos grandes (p. ej. 4000x2252)
├── faces_client.py                # Cliente Python REST para TensorFlow Serving (:predict)
├── classes.json                   # Mapeo de índices de salida a nombres de personas
├── requirements.txt               # Dependencias Python (TensorFlow 2.13.1, Keras 2.13.1, OpenCV, etc.)
├── Dockerfile                     # Imagen personalizada de TensorFlow Serving (puerto 8501)
├── render.yaml                    # Blueprint listo para desplegar en Render.com
├── manifests/faces_model_k8s.yaml # Manifiesto Kubernetes / Okteto opcional
├── .github/workflows/modelops.yml # Pipeline CI/CD de GitHub Actions hacia Docker Hub
├── postman/                       # Colección y payloads JSON listos para importar en Postman
└── facelab_flutter/               # Aplicación cliente multiplataforma en Flutter
```

---

## 1. Entorno Virtual y Entrenamiento

Activar el entorno virtual Python 3.9 ya creado en `.venv` (o crearlo desde cero):

```bash
source .venv/bin/activate
# Si necesitas reinstalar dependencias:
# pip install -r requirements.txt
```

Ejecutar el entrenamiento del modelo CNN:

```bash
python Entrenamiento.py
```

- **Arquitectura CNN (diapositiva 32):**
  `Conv2D(32, 3x3, relu, input=(150,150,1))` → `MaxPooling2D(2x2)` → `Conv2D(64, 3x3, relu)` → `MaxPooling2D(2x2)` → `Flatten()` → `Dense(64, relu)` → `Dense(2, softmax)`.
- **Resultado en prueba (20%, separado antes de aumentar datos):** `99.07%` en imágenes completas y `99.38%` en recortes faciales.
- Exporta automáticamente el modelo a `faces-model/1/` y los eventos de **TensorBoard** a `graphs/`.

### Visualizar en TensorBoard

```bash
tensorboard --logdir='./graphs' --host 0.0.0.0 --port 8080
```

---

## 2. Prueba Local del Modelo (sin Docker)

Probar con imágenes de muestra o pasando una imagen propia:

```bash
python PruebaModelo.py
python PruebaModelo.py --image dataset-face-lab/Mauricio/rostro_100.jpg
```

Para probar en tiempo real con cámara web (detección Haar Cascade):

```bash
python PruebaModelo.py --webcam
```

---

## 3. Servir el Modelo con Docker y TensorFlow Serving

### Opción A: Usando el `Dockerfile` incluido (recomendado)

> Nota: En tu equipo el puerto `8501` está ocupado por Streamlit, por lo que mapeamos el puerto local `8502` hacia el `8501` interno del contenedor (`-p 8502:8501`).

```bash
docker build -t tensorflow-faces-model:latest .
docker run -d --name faces_serving -p 8502:8501 tensorflow-faces-model:latest
```

### Opción B: Flujo manual con `docker cp` y `docker commit` (diapositiva 21)

```bash
docker pull tensorflow/serving
docker run -d --name serving_base tensorflow/serving
docker cp faces-model serving_base:/models/faces-model
docker commit --change "ENV MODEL_NAME faces-model" serving_base <tu_usuario_docker>/tensorflow-faces-model
docker rm -f serving_base
docker run -d --name my_faces_serving -p 8502:8501 <tu_usuario_docker>/tensorflow-faces-model
```

Verificar que el modelo esté activo:

```bash
curl http://localhost:8502/v1/models/faces-model
```

---

## 4. Probar el Servidor REST (Cliente Python y Postman)

### Cliente Python (`faces_client.py`)

```bash
# Prueba por defecto contra localhost:8502 con muestras de Alessandro y Mauricio:
python faces_client.py

# Prueba con una imagen específica o URL desplegada en Render:
python faces_client.py --url https://<tu-servicio>.onrender.com/v1/models/faces-model:predict --image dataset-face-lab/Alessandro/rostro_0.jpg
```

### Postman

1. Abre **Postman** → **Import** → selecciona `postman/FaceLab.postman_collection.json`.
2. Ejecuta las peticiones incluidas (`GET` estado, `POST` predicción Alessandro y `POST` predicción Mauricio).
3. Para apuntar a Render, cambia la variable de colección `base_url` de `http://localhost:8502` a `https://<tu-servicio>.onrender.com`.

---

## 5. CI/CD con GitHub Actions y Despliegue en Render.com

El workflow `.github/workflows/modelops.yml` empaqueta automáticamente `faces-model` en `tensorflow/serving` y publica la imagen en **Docker Hub** en cada `push` a `main` / `master`.

### Configurar Secrets en GitHub (`Settings > Secrets and variables > Actions`):

- `DOCKER_USER`: tu usuario de Docker Hub.
- `DOCKER_PASSWORD`: tu contraseña o Access Token de Docker Hub.
- `MODEL_NAME`: `faces-model` (opcional, por defecto usa `faces-model`).

### Desplegar en Render.com:

1. Entra a [Render Dashboard](https://dashboard.render.com) → **New +** → **Web Service**.
2. Puedes elegir **Deploy an existing image from a registry** usando `docker.io/<DOCKER_USER>/tensorflow-faces-model:latest`, **o** conectar directamente tu repositorio de GitHub (usará el `Dockerfile` / `render.yaml`).
3. Render detectará automáticamente el puerto `8501` y expondrá:
   `https://<tu-servicio>.onrender.com/v1/models/faces-model:predict`

---

## 6. Aplicación Cliente en Flutter (`facelab_flutter/`)

La carpeta `facelab_flutter` contiene el cliente multiplataforma (Web, Android, iOS y Escritorio) adaptado para preprocesar rostros a `150x150x1` en escala de grises y consultar TensorFlow Serving:

```bash
cd facelab_flutter
flutter pub get

# Ejecutar en navegador Chrome (Web) o dispositivo conectado:
flutter devices
flutter run -d chrome
```

Dentro de la app puedes:
- Editar el endpoint REST (`localhost:8502` o tu URL de Render).
- Elegir una imagen desde **Cámara**, **Galería** o usar los botones rápidos **Muestra Alessandro** y **Muestra Mauricio**.
- Enviar la imagen al modelo y visualizar la persona identificada, su probabilidad y la latencia en milisegundos.


---

## 7. Agregar una persona nueva a partir de fotos grandes

El peso del archivo no afecta el tiempo de entrenamiento (la red siempre recibe 150x150), pero cargar y detectar caras en fotos de 4000 px sí hace lento el preprocesamiento. Por eso se recortan una sola vez:

```bash
python PrepararRostros.py --origen fotos-originales/Roberto --persona Roberto
```

Luego agrega el nombre a `listaPersonas` en `Entrenamiento.py`, `faces_client.py`, `PruebaModelo.py` y `facelab_flutter/assets/json/index.json`, y reentrena. `fotos-originales/` está en `.gitignore`.
