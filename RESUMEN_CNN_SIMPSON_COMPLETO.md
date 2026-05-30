# Resumen Ejecutivo: CNN-SIMPSON (Modelo Completo)
## Evaluación Parcial N°2 — Deep Learning (DLY0100)

Este documento presenta una síntesis ejecutiva y técnica de la implementación realizada en el notebook `CNN_SIMPSON_COMPLETO.ipynb` para resolver el problema de clasificación multiclase de imágenes utilizando Redes Neuronales Convolucionales (CNN).

---

## 1. Definición del Problema y Dataset
* **Objetivo:** Clasificar correctamente imágenes de rostros de personajes de *Los Simpsons* en una de **18 clases** predefinidas.
* **Dataset:** Extracción de *The Simpsons Characters Dataset*.
  * **Imágenes de Entrada:** Redimensionadas a $64 \times 64$ píxeles en 3 canales (RGB).
  * **Clases (18):** Homer, Bart, Marge, Lisa, Ned Flanders, Moe, Krusty, entre otros.
  * **Desbalance de Clases:** El dataset presenta un fuerte desbalance (ej. Homer y Bart tienen cientos de imágenes más que Edna Krabappel o el Sujeto de las Historietas), lo que hace indispensable el uso de métricas robustas como el **F1-Score ponderado** y la **Matriz de Confusión**.
  * **Desafíos Visuales:** Cambios en la iluminación, variabilidad de poses/expresiones, fondos dinámicos y pérdida de detalles finos por la baja resolución ($64 \times 64$).

---

## 2. Flujo de Preprocesamiento
Para asegurar una convergencia óptima y evitar el sobreajuste (*overfitting*), se implementa la siguiente tubería (*pipeline*):
1. **Redimensionamiento y Carga:** Redimensionamiento uniforme a $64 \times 64 \times 3$ con OpenCV (`cv2.resize`).
2. **Normalización [0, 1]:** División de los valores de píxeles por `255.0`. Esto estabiliza los gradientes en el entrenamiento y acelera la optimización.
3. **One-Hot Encoding:** Conversión de las etiquetas numéricas (0-17) a vectores binarios para poder usar la pérdida `categorical_crossentropy` combinada con la capa de salida `softmax`.
4. **Partición de Datos (Split Stratified):** División del dataset original en **80% Entrenamiento** y **20% Validación**, estratificado (`stratify=y`) para mantener la proporción original de las clases en ambos sets.

---

## 3. Tabla Comparativa de Arquitecturas Diseñadas

El notebook evalúa e itera sobre **3 arquitecturas** de complejidad creciente:

| Componente / Característica | Modelo 1 (Base) | Modelo 2 (Regularizado) | Modelo 3 (Profundo Optimizado) |
| :--- | :--- | :--- | :--- |
| **Capas Convolucionales** | 3 bloques `Conv2D` + `ReLU` | 5 capas `Conv2D` en 3 bloques | **6 capas `Conv2D` en 4 bloques** |
| **Progresión de Filtros** | 32 $\to$ 64 $\to$ 128 | 64 $\to$ 128 $\to$ 256 | **32 $\to$ 64 $\to$ 128 $\to$ 256** |
| **Regularización** | Ninguna | `BatchNormalization` + `Dropout` | `BatchNormalization` + `Dropout` |
| **Aumento de Datos** | Sin aumento | Con `ImageDataGenerator` | **Con `ImageDataGenerator`** |
| **Reducción a Densas** | `Flatten` | `Flatten` | **`GlobalAveragePooling2D`** |
| **Optimizador y LR** | Adam (lr = 0.001) | Adam (lr = 0.001) | **Adam (lr = 0.0005)** |
| **Batch Size** | 64 | 64 | **32** |
| **Overfitting observado** | **Muy Alto** (Fuerte brecha) | Moderado | **Muy Bajo** (Convergencia suave) |
| **Resultado Relativo** | Desempeño base | Desempeño medio-alto | **Desempeño Excelente (Ganador)** |

---

## 4. Análisis Detallado de los Cambios Clave

### A. Regularización Estructural y Dropout
* **BatchNormalization:** Se aplica después de cada capa convolucional. Esto normaliza la salida de los filtros, mitiga el desvanecimiento de gradientes y actúa como un regularizador ligero, permitiendo tasas de aprendizaje más estables.
* **Dropout (0.2 a 0.5):** Desactiva aleatoriamente conexiones durante el entrenamiento. Obliga a la red a no depender de características específicas o píxeles concretos, distribuyendo el conocimiento por toda la red.

### B. Aumento de Datos (Data Augmentation)
Se utiliza `ImageDataGenerator` en tiempo de entrenamiento para aplicar de forma aleatoria:
* Rotaciones (hasta 15°).
* Desplazamientos de ancho y alto (10%).
* Zoom (10%).
* Espejo horizontal (`horizontal_flip=True`).

*Impacto:* Combate el overfitting de forma drástica al presentarle a la red variantes únicas de la misma imagen en cada época, aumentando virtualmente el tamaño del dataset.

### C. Global Average Pooling 2D vs. Flatten
* En lugar de aplanar la salida tridimensional del último bloque convolucional (lo cual genera millones de parámetros al conectarse con una capa densa y causa sobreajuste), **`GlobalAveragePooling2D` toma el promedio de cada canal espacial**.
* *Resultado:* Reduce drásticamente el conteo de parámetros, simplifica el modelo estructuralmente y actúa como un poderoso regularizador innato.

---

## 5. Criterios de Selección del Modelo Final (Modelo 3)

El **Modelo 3 (Profundo Optimizado)** es seleccionado como el modelo definitivo por las siguientes justificaciones técnicas:
1. **Capacidad de Generalización:** Presenta la menor brecha entre la curva de entrenamiento y la curva de validación. Las curvas de pérdida convergen de manera estable.
2. **Robustez Multiclase:** Obtiene el **F1-Score ponderado más alto** en el conjunto de prueba independiente, garantizando que clasifica correctamente incluso las clases con menor representación en comparación al Modelo 1 y 2.
3. **Eficiencia de Parámetros:** Gracias al uso de `GlobalAveragePooling2D`, reduce el riesgo de memorizar imágenes del set de entrenamiento.
4. **Callbacks de Aprendizaje:** El uso de `EarlyStopping` (paciencia = 8, restaurando los mejores pesos) y `ReduceLROnPlateau` (factor = 0.5) permite exprimir la precisión en las épocas finales reduciendo la tasa de aprendizaje cuando la pérdida se estanca.

---

## 6. Conclusiones y Trabajo Futuro
* **Logro:** Se construyó una solución robusta "end-to-end" capaz de generalizar y predecir correctamente sobre imágenes no vistas de personajes similares con un desempeño balanceado.
* **Lección Principal:** En problemas reales con datasets pequeños e imprecisos, la regularización (Dropout + BatchNorm) y la arquitectura estructural (GlobalAveragePooling) son significativamente más importantes que simplemente agregar más neuronas densas.
* **Futuras Mejoras:**
  1. Implementar **Transfer Learning** (Fine-tuning de ResNet50 o MobileNetV2 pre-entrenados en ImageNet).
  2. Incrementar la resolución de entrada de $64 \times 64$ a $128 \times 128$ para capturar micro-detalles.
  3. Resolver el desbalance de clases usando funciones de pérdida ponderadas (`class_weights`).
