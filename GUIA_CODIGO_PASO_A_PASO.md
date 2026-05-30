# 🔬 Guía del Código Paso a Paso — CNN Simpsons
## Explicación línea por línea para principiantes

---

## 📌 Celda 1: Importación de Librerías

```python
from google.colab.patches import cv2_imshow   # Permite mostrar imágenes en Colab (cv2.imshow no funciona en Colab)
import cv2                                     # OpenCV: lee imágenes desde archivos y las redimensiona
import os                                      # Permite trabajar con rutas de archivos y carpetas
import numpy as np                             # NumPy: matemáticas con arrays (las imágenes son arrays)
import keras                                   # API de alto nivel para redes neuronales
import glob                                    # Busca archivos con patrones (ej. todos los .jpg)
import matplotlib.pyplot as plt                # Crea gráficos (curvas, barras, etc.)
%matplotlib inline                             # Hace que los gráficos se muestren dentro del notebook

import tensorflow as tf                        # Motor de Deep Learning de Google
from tensorflow.keras import layers            # Capas individuales para construir redes
from tensorflow.keras import Model             # Clase base para modelos
from keras.models import Sequential            # Modelo secuencial: capas una tras otra
from keras.layers import Dense                 # Capa totalmente conectada (cada neurona conecta con todas)
from keras.layers import Dropout               # Apaga neuronas al azar para evitar overfitting
from keras.layers import Flatten               # Convierte volumen 3D en vector 1D
from keras.layers import BatchNormalization    # Normaliza activaciones entre capas
from keras.layers import MaxPooling2D          # Reduce tamaño tomando el valor máximo
from keras.layers import Conv2D                # Capa convolucional: aplica filtros a la imagen
from tensorflow.keras.preprocessing.image import ImageDataGenerator  # Genera variaciones de imágenes (Data Augmentation)
from keras.optimizers import Adam, SGD         # Algoritmos que ajustan los pesos
from keras.callbacks import EarlyStopping      # Para el entrenamiento si no mejora
from keras.callbacks import ReduceLROnPlateau  # Reduce learning rate si se estanca

import pandas as pd                            # Tablas de datos
import seaborn as sns                          # Gráficos bonitos (para la matriz de confusión)
from sklearn.metrics import confusion_matrix   # Calcula la matriz de confusión
from sklearn.metrics import classification_report  # Reporte completo: precision, recall, F1
from sklearn.metrics import f1_score, accuracy_score  # Métricas individuales
from sklearn.model_selection import train_test_split   # Divide datos en train/validación
```

**¿Qué hace este bloque?** Carga todas las herramientas que necesitamos. Es como abrir la caja de herramientas antes de empezar a trabajar.

```python
plt.style.use('seaborn-v0_8-darkgrid')       # Estilo visual bonito para gráficos
plt.rcParams['figure.figsize'] = (12, 6)      # Tamaño por defecto de los gráficos
plt.rcParams['font.size'] = 12                # Tamaño de fuente legible

print("TensorFlow versión:", tf.__version__)
print("GPU disponible:", tf.config.list_physical_devices('GPU'))
# ↑ Verifica que TensorFlow funciona y que hay GPU disponible (IMPORTANTE para velocidad)
```

---

## 📌 Celda 2: Montar Google Drive

```python
from google.colab import drive
drive.mount('/content/drive')
```

**¿Qué hace?** Conecta tu Google Drive a Colab para que puedas acceder a los archivos del dataset. Te pedirá permiso la primera vez.

**Analogía:** Es como insertar un pendrive en tu computador. Después de esto, puedes ver tus archivos de Drive en la ruta `/content/drive/MyDrive/`.

---

## 📌 Celda 3: Descomprimir Dataset

```python
TRAIN_TAR_PATH = "/content/drive/MyDrive/simpsons/simpsons_train.tar.gz"
TEST_TAR_PATH  = "/content/drive/MyDrive/simpsons/simpsons_test.tar.gz"
```
↑ Define DÓNDE están los archivos comprimidos en tu Drive. **Ajusta estas rutas** si los guardaste en otra carpeta.

```python
!mkdir -p /content/simpsons_train     # Crea carpeta destino para entrenamiento
!mkdir -p /content/simpsons_test      # Crea carpeta destino para test
!tar -xzf "{TRAIN_TAR_PATH}" -C /content/simpsons_train  # Descomprime train
!tar -xzf "{TEST_TAR_PATH}"  -C /content/simpsons_test   # Descomprime test
```

- `!` = ejecuta un comando de terminal (Linux) dentro de Colab
- `mkdir -p` = crea la carpeta (si ya existe, no da error)
- `tar -xzf` = descomprime un archivo `.tar.gz` (`x`=extraer, `z`=gzip, `f`=archivo)
- `-C` = carpeta de destino

---

## 📌 Celda 4: Configuración del Dataset

```python
MAP_CHARACTERS = {
    0:  'abraham_grampa_simpson',
    1:  'apu_nahasapeemapetilon',
    # ... hasta
    17: 'sideshow_bob'
}
```
**¿Qué es?** Un diccionario que asigna un **número** a cada **personaje**. El modelo trabaja con números, no con nombres. Cuando el modelo predice "7", sabemos que es Homer Simpson.

```python
IMG_SIZE = 64
```
**¿Qué es?** Todas las imágenes se redimensionarán a **64×64 píxeles**. Esto es necesario porque una CNN necesita que TODAS las imágenes tengan el mismo tamaño.

```python
DATASET_TRAIN_PATH = "/content/simpsons_train/simpsons_dataset"
DATASET_TEST_PATH  = "/content/simpsons_test/kaggle_simpson_testset"
```
**¿Qué es?** Las rutas donde quedaron las imágenes después de descomprimir. El train tiene una carpeta por personaje, el test tiene todos los archivos sueltos.

---

## 📌 Celda 5: Funciones de Carga de Datos

### `load_train_set()` — Línea por línea:

```python
def load_train_set(dirname, map_characters, verbose=True):
    X_train, y_train = [], []          # Listas vacías para imágenes y etiquetas
    
    for label, character in map_characters.items():    # Recorre cada personaje (0→abraham, 1→apu, etc.)
        char_path = os.path.join(dirname, character)   # Construye la ruta: /ruta/homer_simpson
        
        if not os.path.exists(char_path):              # Si no existe la carpeta, avisa y salta
            print(f"[ADVERTENCIA] No se encontró la carpeta: {char_path}")
            continue
        
        files = [f for f in os.listdir(char_path) if f.endswith(".jpg")]  # Lista todos los .jpg
        
        for image_name in files:                       # Por cada imagen .jpg:
            image = cv2.imread(os.path.join(char_path, image_name))  # Lee la imagen como array NumPy
            X_train.append(cv2.resize(image, (IMG_SIZE, IMG_SIZE)))  # Redimensiona a 64×64 y guarda
            y_train.append(label)                      # Guarda la etiqueta numérica (ej. 7 para Homer)
    
    return np.array(X_train), np.array(y_train)        # Convierte listas a arrays NumPy
```

**Resultado:** `X` = array de forma `(N, 64, 64, 3)` donde N = total de imágenes, 64×64 = tamaño, 3 = canales RGB. `y` = array de etiquetas `[7, 2, 11, 7, ...]`

### `load_test_set()` — Diferencia clave:

```python
char_name = "_".join(os.path.basename(filename).split('_')[:-1])
```
↑ En el set de test, el nombre del archivo dice a quién pertenece: `homer_simpson_42.jpg` → toma `homer_simpson` (quita el último `_42`).

---

## 📌 Celda 6: Cargar y Barajar

```python
X, y   = load_train_set(DATASET_TRAIN_PATH, MAP_CHARACTERS)   # Carga TODAS las imágenes de train
X_t, y_t = load_test_set(DATASET_TEST_PATH, MAP_CHARACTERS)   # Carga TODAS las imágenes de test

perm = np.random.permutation(len(X))  # Genera una permutación aleatoria de índices [3, 0, 7, 1, ...]
X, y = X[perm], y[perm]               # Reordena imágenes Y etiquetas con el mismo orden aleatorio
```

**¿Por qué barajar?** Sin barajar, las imágenes están ordenadas por personaje (todas las de Homer juntas, todas las de Bart juntas). Si tomamos el último 20% como validación, solo tendríamos los últimos personajes. Barajar garantiza que cada split tenga todos los personajes.

---

## 📌 Celda 7: Exploración Visual — Gráfico de Barras

```python
char_counts = {}
for label, character in MAP_CHARACTERS.items():
    char_path = os.path.join(DATASET_TRAIN_PATH, character)
    if os.path.exists(char_path):
        count = len([f for f in os.listdir(char_path) if f.endswith('.jpg')])
        char_counts[character.replace('_', ' ').title()] = count
```
↑ Cuenta cuántas imágenes `.jpg` hay en la carpeta de cada personaje y lo guarda en un diccionario.

```python
fig, ax = plt.subplots(figsize=(14, 6))                  # Crea figura de 14×6 pulgadas
colors = plt.cm.viridis(np.linspace(0.2, 0.9, len(char_counts)))  # Genera colores de un gradiente
bars = ax.barh(list(char_counts.keys()), list(char_counts.values()), color=colors)  # Barras horizontales
ax.set_xlabel('Cantidad de Imágenes', fontsize=13)
ax.set_title('Distribución de Imágenes por Personaje...', fontsize=14, fontweight='bold')
```
↑ Crea un gráfico de barras horizontales que muestra cuántas imágenes tiene cada personaje. **Esto revela el desbalance del dataset.**

---

## 📌 Celda 8: Muestras Visuales de Personajes

```python
fig, axes = plt.subplots(3, 6, figsize=(18, 9))  # Grilla de 3 filas × 6 columnas = 18 slots
for idx, (label, character) in enumerate(MAP_CHARACTERS.items()):
    row, col = idx // 6, idx % 6        # Calcula posición: 0→(0,0), 1→(0,1), 6→(1,0), etc.
    mask = y == label                     # Máscara booleana: True donde y es este personaje
    img = X[mask][0]                      # Toma la primera imagen de este personaje
    axes[row, col].imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))  # Muestra (convierte BGR→RGB)
    axes[row, col].set_title(character...)  # Título con el nombre
    axes[row, col].axis('off')            # Quita los ejes
```

**Nota sobre `cv2.cvtColor(img, cv2.COLOR_BGR2RGB)`:** OpenCV lee imágenes en formato **BGR** (Azul-Verde-Rojo), pero Matplotlib espera **RGB** (Rojo-Verde-Azul). Sin esta conversión, los colores se verían invertidos.

---

## 📌 Celda 9: Preprocesamiento

```python
NUM_CLASSES = len(MAP_CHARACTERS)  # 18
```

### Paso 1: Normalización
```python
X_norm = X.astype('float32') / 255.0      # Convierte a float y divide por 255
X_t_norm = X_t.astype('float32') / 255.0
```
- `.astype('float32')` → cambia de entero (0-255) a decimal, necesario para la división
- `/ 255.0` → lleva de [0, 255] a [0.0, 1.0]
- **Se aplica a TRAIN y TEST por igual**

### Paso 2: One-Hot Encoding
```python
y_one_hot = tf.keras.utils.to_categorical(y, NUM_CLASSES)
# Ejemplo: y=7 → [0,0,0,0,0,0,0,1,0,0,0,0,0,0,0,0,0,0]
#                                 ↑ posición 7 = Homer
```

### Paso 3: Split Train/Validation
```python
X_train, X_val, y_train, y_val = train_test_split(
    X_norm, y_one_hot,
    test_size=0.2,         # 20% para validación
    random_state=42,       # Semilla para reproducibilidad (siempre el mismo split)
    stratify=y             # Mantiene la misma proporción de cada clase en train y val
)
```
- `stratify=y` es MUY importante: sin esto, podría pasar que toda la validación sea de un solo personaje

---

## 📌 Celda 10: Modelo 1 (Base)

```python
def build_model_v1():
    model = Sequential([   # "Sequential" = las capas van una tras otra, en orden
```

### Bloque 1:
```python
        Conv2D(32, (3, 3), activation='relu', padding='same', input_shape=(IMG_SIZE, IMG_SIZE, 3)),
        #  ↑32 filtros  ↑tamaño 3×3   ↑activación    ↑mantiene tamaño   ↑forma de entrada: 64×64 con 3 colores
        MaxPooling2D((2, 2)),
        # ↑ Reduce de 64×64 a 32×32 tomando el máximo de cada cuadrado 2×2
```
- `32` filtros = busca 32 patrones diferentes (bordes verticales, horizontales, diagonales, colores...)
- `(3, 3)` = cada filtro mira un cuadrado de 3×3 píxeles a la vez
- `activation='relu'` = si el resultado es negativo, lo convierte a 0
- `padding='same'` = agrega bordes de ceros para que la salida tenga el mismo tamaño
- `input_shape` = solo se pone en la PRIMERA capa

### Bloques 2 y 3: Igual pero con más filtros (64, 128)
Cada bloque reduce el tamaño a la mitad: 64→32→16→8

### Clasificador:
```python
        Flatten(),                              # 8×8×128 = 8,192 valores en un vector
        Dense(256, activation='relu'),          # 256 neuronas totalmente conectadas
        Dense(NUM_CLASSES, activation='softmax') # 18 neuronas, una por personaje
    ])
```
- `Flatten()` convierte el volumen 3D en un vector 1D
- `Dense(256)` = capa oculta que combina las features para clasificar
- `Dense(18, softmax)` = capa final que da la probabilidad de cada personaje

```python
model_v1.summary()  # Imprime tabla con: nombre de capa, forma de salida, Nº de parámetros
```

---

## 📌 Celda 11: Compilación

```python
model_v1.compile(
    optimizer=Adam(learning_rate=0.001),    # Algoritmo que ajusta pesos. LR=0.001 es el default
    loss='categorical_crossentropy',         # Función que mide el error (para multiclase con one-hot)
    metrics=['accuracy']                     # Métrica que queremos ver durante el entrenamiento
)
```

**Analogía:** Compilar es como decirle al modelo: "Cuando te equivoques, usa ESTA fórmula para medir tu error, y usa ESTE método para corregirte".

---

## 📌 Celda 12: Entrenamiento

```python
callbacks_v1 = [
    EarlyStopping(
        monitor='val_loss',           # Vigila el error en validación
        patience=5,                   # Si no mejora en 5 épocas seguidas → para
        restore_best_weights=True,    # Vuelve a los pesos de la mejor época
        verbose=1                     # Imprime cuando se activa
    ),
    ReduceLROnPlateau(
        monitor='val_loss',           # Vigila el error en validación
        factor=0.5,                   # Multiplica el LR por 0.5 (lo reduce a la mitad)
        patience=3,                   # Si no mejora en 3 épocas → reduce LR
        min_lr=1e-6                   # No bajar de 0.000001
    )
]
```

```python
history_v1 = model_v1.fit(
    X_train, y_train,                 # Datos de entrenamiento
    epochs=30,                        # Máximo 30 vueltas al dataset
    batch_size=64,                    # Procesa 64 imágenes a la vez
    validation_data=(X_val, y_val),   # Datos de validación (NO se entrenan, solo se evalúan)
    callbacks=callbacks_v1,           # Controles automáticos
    verbose=1                         # Muestra progreso por época
)
```

- `history` guarda todo el historial: accuracy y loss por época, para graficar después
- En cada época el modelo ve TODAS las imágenes de entrenamiento
- Después de cada época, evalúa con los datos de validación (sin aprender de ellos)

---

## 📌 Celda 13: Curvas de Entrenamiento

```python
def plot_training_curves(history, title='Modelo'):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 5))  # 2 gráficos lado a lado

    # Gráfico 1: ACCURACY
    ax1.plot(history.history['accuracy'], label='Train Accuracy')      # Línea de accuracy de train
    ax1.plot(history.history['val_accuracy'], label='Val Accuracy')    # Línea de accuracy de validación
    # ↑ history.history es un diccionario con las métricas de cada época

    # Gráfico 2: LOSS
    ax2.plot(history.history['loss'], label='Train Loss')
    ax2.plot(history.history['val_loss'], label='Val Loss')
```

**¿Qué buscamos en estos gráficos?**
- **Buen modelo:** Ambas líneas suben (accuracy) o bajan (loss) juntas
- **Overfitting:** Train sigue mejorando pero Val se estanca → las líneas se separan

---

## 📌 Celda 14: Función de Evaluación

```python
def evaluate_model(model, X_test, y_test_onehot, y_test_labels, map_chars, model_name):
    y_pred_proba = model.predict(X_test)            # Genera predicciones (probabilidades)
    # ↑ Resultado: array de (N, 18) → cada fila tiene 18 probabilidades
    
    y_pred = np.argmax(y_pred_proba, axis=1)         # Toma la clase con mayor probabilidad
    # ↑ Ejemplo: [0.01, 0.02, ..., 0.85, ...] → argmax = 7 (Homer)
    
    y_true = y_test_labels                           # Etiquetas reales
    
    acc = accuracy_score(y_true, y_pred)             # % de aciertos totales
    f1 = f1_score(y_true, y_pred, average='weighted')  # F1 ponderado por clase
    
    # Reporte de clasificación: precision, recall, F1 POR CADA personaje
    print(classification_report(y_true, y_pred, target_names=target_names))
    
    # Matriz de confusión como mapa de calor
    cm = confusion_matrix(y_true, y_pred)
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ...)
    # ↑ annot=True muestra números, fmt='d' formato entero, cmap='Blues' colores azules
```

---

## 📌 Celda 15: Modelo 2 — Data Augmentation

```python
datagen = ImageDataGenerator(
    rotation_range=15,        # Rota la imagen hasta ±15°
    width_shift_range=0.1,    # Mueve horizontalmente hasta 10%
    height_shift_range=0.1,   # Mueve verticalmente hasta 10%
    horizontal_flip=True,     # Espeja horizontalmente (como un espejo)
    zoom_range=0.1,           # Zoom in/out hasta 10%
    fill_mode='nearest'       # Los píxeles vacíos se rellenan con el vecino más cercano
)
datagen.fit(X_train)          # Calcula estadísticas del dataset para las transformaciones
```

**¿Qué hace?** En cada época, cada imagen se transforma ligeramente de forma aleatoria. Así el modelo nunca ve exactamente la misma imagen dos veces. Es como tener un dataset infinito.

### Arquitectura Modelo 2 — Diferencias clave:

```python
Conv2D(64, ...),           # Empieza con MÁS filtros (64 vs 32)
BatchNormalization(),      # NUEVO: normaliza activaciones → entrenamiento más estable
Conv2D(64, ...),           # Dos conv seguidas antes del pooling → más features
BatchNormalization(),
MaxPooling2D((2, 2)),
Dropout(0.25),             # NUEVO: apaga 25% de neuronas al azar
```

```python
# En el clasificador:
Dense(512, activation='relu'),   # Más neuronas (512 vs 256)
BatchNormalization(),
Dropout(0.5),                    # Apaga 50% de neuronas (más agresivo en capas Dense)
```

### Entrenamiento con Augmentation:
```python
history_v2 = model_v2.fit(
    datagen.flow(X_train, y_train, batch_size=64),  # ← EN VEZ de X_train directamente
    #            ↑ genera batches con imágenes transformadas al vuelo
    epochs=40,                    # Más épocas porque cada época es "diferente"
    validation_data=(X_val, y_val),  # Validación SIN augmentation (datos reales)
```

---

## 📌 Celda 16-17: Modelo 3 — Arquitectura Profunda

```python
from tensorflow.keras.layers import GlobalAveragePooling2D

# 4 bloques conv (vs 3 del modelo 1)
# Dropout progresivo: 0.2 → 0.25 → 0.3 → 0.3 (aumenta en capas más profundas)

GlobalAveragePooling2D(),   # EN VEZ DE Flatten()
# ↑ Toma el PROMEDIO de cada feature map completo
# Feature map 4×4×256 → vector de 256 valores (en vez de 4×4×256 = 4096)
# Resultado: MUCHOS MENOS parámetros → menos overfitting
```

```python
model_v3.compile(optimizer=Adam(learning_rate=0.0005), ...)  # LR más bajo: 0.0005 vs 0.001
# ↑ Aprende más lento pero más preciso, menos riesgo de "saltarse" el mínimo

history_v3 = model_v3.fit(
    datagen.flow(X_train, y_train, batch_size=32),  # Batch más pequeño: 32 vs 64
    epochs=50,                                       # Más épocas por el LR bajo
```

---

## 📌 Celda 18: Tabla y Gráfico Comparativo

```python
results = pd.DataFrame({
    'Modelo': ['Modelo 1 (Base)', 'Modelo 2 (Regularizado)', 'Modelo 3 (Profundo)'],
    'Accuracy (test)': [f'{acc_v1:.4f}', f'{acc_v2:.4f}', f'{acc_v3:.4f}'],
    'F1-Score (test)': [f'{f1_v1:.4f}', f'{f1_v2:.4f}', f'{f1_v3:.4f}'],
})
```
↑ Crea una tabla comparativa con los resultados de los 3 modelos.

```python
# Gráfico de barras comparativo
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
bars1 = ax1.bar(models, accs, color=colors)  # Barras de Accuracy
bars2 = ax2.bar(models, f1s, color=colors)   # Barras de F1-Score
```
↑ Dos gráficos de barras lado a lado comparando accuracy y F1-score de cada modelo.

---

## 📌 Celda 19: Curvas Comparativas

```python
for hist, name, color in [(history_v1, 'M1', 'blue'), (history_v2, 'M2', 'green'), (history_v3, 'M3', 'red')]:
    ax1.plot(hist.history['val_accuracy'], label=name, color=color)
    ax2.plot(hist.history['val_loss'], label=name, color=color)
```
↑ Superpone las curvas de validación de los 3 modelos en un solo gráfico. Permite ver visualmente cuál converge mejor y cuál tiene menor loss.

---

## 📌 Celda 20: Selección del Modelo Final

```python
best_scores = {
    'Modelo 1': (acc_v1, f1_v1, model_v1, history_v1),
    'Modelo 2': (acc_v2, f1_v2, model_v2, history_v2),
    'Modelo 3': (acc_v3, f1_v3, model_v3, history_v3)
}

best_name = max(best_scores, key=lambda k: best_scores[k][1])  # El que tenga MAYOR F1-score
# ↑ Usamos F1 (no accuracy) porque es más justo con datasets desbalanceados
```

---

## 🗺️ Resumen del Flujo Completo

```
1. IMPORTAR librerías
2. MONTAR Google Drive  
3. DESCOMPRIMIR dataset (.tar.gz)
4. CONFIGURAR mapeo de personajes, tamaño de imagen, rutas
5. CARGAR imágenes con OpenCV → arrays NumPy
6. EXPLORAR: gráficos de distribución + muestras visuales
7. PREPROCESAR: normalizar ÷255, one-hot encoding, split 80/20
8. MODELO 1: definir → compilar → entrenar → graficar → evaluar
9. MODELO 2: + BatchNorm + Dropout + DataAug → entrenar → evaluar
10. MODELO 3: + 4 bloques + GlobalAvgPool + LR bajo → entrenar → evaluar
11. COMPARAR: tabla + gráficos de barras + curvas superpuestas
12. ELEGIR el mejor modelo basado en F1-score
13. CONCLUSIONES: logros, limitaciones, mejoras futuras
```
