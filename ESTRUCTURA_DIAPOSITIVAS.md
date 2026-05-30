# 📊 Estructura Diapositivas — Defensa Oral CNN Simpsons
## Guía para el 70% de la Calificación (Presentación Individual — Máx. 10 Minutos)

Para asegurar la nota máxima en la presentación (que vale el **70% de la evaluación total**), tu apoyo visual debe ser impecable, profesional y centrado en las decisiones de ingeniería de datos y arquitectura de software. Aquí tienes una estructura de **8 diapositivas** perfectamente alineada con la rúbrica de evaluación:

---

### 🗂️ Diapositiva 1: Portada e Introducción (Tiempo sugerido: 1 minuto)
* **Título:** Clasificación Multiclase de Personajes de Los Simpsons usando Redes Neuronales Convolucionales (CNN).
* **Subtítulo:** Evaluación Parcial N°2 — Deep Learning (DLY0100).
* **Integrantes:** [Nombres Completos].
* **Contenido Visual:** Logotipo de la institución y una captura representativa del dataset de Los Simpsons.
* **Qué decir:** 
  > *"Estimado docente y compañeros, hoy presentaremos nuestra solución práctica de Deep Learning para resolver un problema de clasificación automática de imágenes utilizando Redes Neuronales Convolucionales (CNN) sobre un conjunto de datos de 18 personajes de Los Simpsons. Explicaremos nuestro proceso de diseño, los desafíos de los datos, las decisiones de optimización y compararemos tres arquitecturas convolucionales para justificar técnicamente nuestro modelo final."*

---

### 🗂️ Diapositiva 2: Exploración e Implicancias del Dataset (Tiempo sugerido: 1.5 minutos)
* **Título:** Análisis Exploratorio de Datos (EDA) e Implicancias en el Aprendizaje.
* **Elementos Visuales:** 
  * Gráfico de barras horizontales mostrando el desbalance de clases (Homer ~2000 imgs vs Comic Book Guy ~200 imgs).
  * Muestras de 6 personajes distintos.
* **Puntos Clave a Exponer:**
  * **Volumen de Datos:** ~20,000 imágenes en total.
  * **Resolución Seleccionada:** 64×64 píxeles (justificación: balance óptimo entre consumo de memoria en Colab y retención de características macro como color de cabello, piel amarilla y contornos).
  * **Problema del Desbalance:** Explicar cómo el desbalance puede sesgar al modelo hacia los personajes mayoritarios y por qué el Accuracy puro no es suficiente, justificando el uso de **Weighted F1-Score**.
  * **Desafíos Visuales:** Variaciones de iluminación, poses, expresiones, y fondos variables en las caricaturas.

---

### 🗂️ Diapositiva 3: Preprocesamiento de Datos (Tiempo sugerido: 1 minuto)
* **Título:** Preprocesamiento y Preparación de la Información.
* **Elementos Visuales:** Diagrama conceptual del pipeline de datos:
  `Imágenes Originales (BGR)` ➔ `Redimensionamiento (64x64)` ➔ `Normalización (Min-Max [0, 1])` ➔ `One-Hot Encoding` ➔ `División Estratificada (80/20)`.
* **Puntos Clave a Exponer:**
  * **Normalización (`/255.0`):** Explicar que estabiliza el cálculo de gradientes y acelera la convergencia de las funciones de activación.
  * **One-Hot Encoding:** Explicar la conversión de etiquetas numéricas a vectores binarios para contrastar con la capa de salida `Softmax`.
  * **División Estratificada (`stratify=y`):** Justificar que asegura que el set de validación (20%) mantenga las mismas proporciones de personajes que el set de entrenamiento, evitando sesgos.

---

### 🗂️ Diapositiva 4: Modelo 1 (Base) y Diagnóstico de Desempeño (Tiempo sugerido: 1.5 minutos)
* **Título:** Arquitectura Base (Modelo 1) y Curvas de Aprendizaje.
* **Elementos Visuales:**
  * Estructura resumida: 3 bloques de `Conv2D` (32➔64➔128 filtros 3×3) + `MaxPooling2D` ➔ `Flatten` ➔ `Dense(256)` ➔ `Dense(18)`.
  * Gráfico de las curvas de Accuracy y Loss en entrenamiento y validación.
* **Puntos Clave a Exponer:**
  * **Justificación de Capas:** 3 bloques convolucionales son ideales para reducir el volumen de 64×64 hasta 8×8 antes del clasificador.
  * **El Diagnóstico Crítico (Overfitting):** Mostrar la brecha en los gráficos (Train Accuracy subiendo a 98%, mientras Val Accuracy se estanca en 75%).
  * **Conclusión de este modelo:** La falta de regularización causa que el modelo memorice el dataset. Se requiere regularización y Data Augmentation.

---

### 🗂️ Diapositiva 5: Modelo 2 (Regularización y Data Augmentation) (Tiempo sugerido: 1.5 minutos)
* **Título:** Modelo 2: Robustez Mediante Regularización Dinámica.
* **Elementos Visuales:**
  * Lista de cambios: Batch Normalization, Dropout (0.25 en Conv, 0.50 en Dense).
  * Explicación gráfica de transformaciones de imágenes (rotación 15°, zoom 10%, espejo horizontal).
* **Puntos Clave a Exponer:**
  * **Data Augmentation:** Justificar que rotaciones sutiles y espejados horizontales enseñan al modelo variaciones espaciales lógicas sin perder la naturaleza del personaje (no se usa espejo vertical porque Homer no aparece de cabeza).
  * **Batch Normalization:** Explicar que normaliza los feature maps intermedios, reduciendo el "internal covariate shift" y permitiendo gradientes estables.
  * **Dropout:** Explicar que apaga aleatoriamente neuronas durante cada batch de entrenamiento para evitar co-adaptación de pesos (fuerza a aprender características redundantes y generales).

---

### 🗂️ Diapositiva 6: Modelo 3 (Optimizado) y Técnicas Avanzadas (Tiempo sugerido: 1.5 minutos)
* **Título:** Modelo 3: Reducción Estructural y Profundidad.
* **Elementos Visuales:**
  * Estructura: 4 bloques convolucionales con Dropout progresivo (0.20 ➔ 0.25 ➔ 0.30 ➔ 0.30).
  * Reemplazo de `Flatten()` por `GlobalAveragePooling2D()`.
* **Puntos Clave a Exponer:**
  * **Global Average Pooling:** Justificar su uso teórico para reducir parámetros de **2 millones a 65 mil** (eliminando overfitting en densas), pero explicar el riesgo empírico: en resoluciones pequeñas (4x4), GAP destruye la estructura espacial de los píxeles, dificultando la clasificación de personajes con rasgos geométricos similares.
  * **Learning Rate Reducido (0.0005):** Explicar que un paso más corto y conservador combinado con `ReduceLROnPlateau` previene que la red se salte mínimos globales de error.
  * **Batch Size de 32:** Justificar que lotes más pequeños introducen un "ruido constructivo" en el cálculo del gradiente, mejorando la generalización.

---

### 🗂️ Diapositiva 7: Resultados Comparativos de Desempeño (Tiempo sugerido: 1.5 minutos)
* **Título:** Comparación de Rendimiento de las 3 Arquitecturas.
* **Elementos Visuales:**
  * Tabla comparativa con Accuracy y F1-Score en test.
  * Gráfico de barras comparativo de Accuracy y F1-Score de los 3 modelos.
  * Mapa de calor de la Matriz de Confusión del modelo final.
* **Puntos Clave a Exponer:**
  * **Evidencia de la Comparación:** Resaltar que el **Modelo 2 (Regularizado)** fue el claro ganador empírico con **81.24% de Accuracy y 81.47% de F1-Score**, superando al Modelo 3 (64.94%). Justificar científicamente por qué el Flatten en Modelo 2 preservó la estructura espacial que GAP borró en el Modelo 3.
  * **Análisis de la Matriz de Confusión:** Comentar qué clases obtuvieron 100% de efectividad y cuáles presentaron ligeras confusiones, asociándolas a similitudes visuales o desbalance residual de datos.

---

### 🗂️ Diapositiva 8: Conclusiones y Experimentos Futuros (Tiempo sugerido: 0.5 minutos)
* **Título:** Conclusiones, Limitaciones y Siguientes Pasos.
* **Puntos Clave a Exponer:**
  * **Logro del Objetivo:** Creación exitosa de un pipeline extremo a extremo con alta precisión.
  * **Limitaciones:** Resolución reducida a 64×64 e infraestructura de GPU gratuita que restringe entrenamientos prolongados.
  * **Mejoras Futuras Propuestas:**
    1. Implementar **Transfer Learning** utilizando arquitecturas avanzadas pre-entrenadas como *ResNet50* o *EfficientNetB0*.
    2. Utilizar técnicas de **Oversampling** o pesos de clase (*Class Weights*) para compensar el desbalance severo.
    3. Incrementar la resolución a 128×128.
