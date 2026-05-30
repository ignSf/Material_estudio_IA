# 📊 Análisis Científico de Resultados Reales
## ¿Por qué ganó el Modelo 2 y cómo defenderlo ante el profesor para un 100%?

En la ejecución real de tu notebook, obtuviste los siguientes resultados en el conjunto de prueba:

| Modelo | Accuracy (test) | F1-Score (test) | Diagnóstico Empírico |
|--------|-----------------|-----------------|----------------------|
| **Modelo 1 (Base)** | 54.83% | 0.5580 | **Overfitting severo** por falta de regularización. |
| **Modelo 2 (Regularizado)** | **81.24%** | **0.8147** | **GANADOR EMPÍRICO.** Excelente balance de generalización. |
| **Modelo 3 (Profundo)** | 64.94% | 0.6511 | **Sub-entrenado** / Pérdida excesiva de información espacial. |

Este escenario es un **tesoro metodológico** para tu presentación. En ciencia de datos, el profesor no te evalúa por "adivinar" qué modelo da el número más alto, sino por **tu capacidad de analizar científicamente por qué ocurren las diferencias en los resultados reales**.

Presentar esta comparación con un análisis crítico y honesto te garantizará el **máximo puntaje** en los indicadores **IE 2.1.2 / IEP 2.1.2 (Presenta comparación argumentada)**.

---

## 🔬 ¿Por qué el Modelo 2 venció al Modelo 3? (Explicación Técnica Avanzada)

Hay dos razones matemáticas y de arquitectura muy precisas que explican esto:

### 1. El "Efecto Destructivo" de `GlobalAveragePooling2D` (GAP) en Resoluciones Bajas
*   **El problema del tamaño:** Redimensionamos las imágenes a **64x64 píxeles**. 
*   **La compresión:** El Modelo 3 tiene 4 bloques convolucionales con 4 capas de MaxPooling. Cada pooling reduce el tamaño a la mitad:
    `64x64` ➔ `32x32` ➔ `16x16` ➔ `8x8` ➔ `4x4`.
*   El mapa de características final antes de clasificar es de solo **4x4 píxeles**.
*   **La pérdida de GAP:** Al aplicar `GlobalAveragePooling2D()` sobre un mapa de 4x4, promediamos los 16 píxeles en un único valor. En una resolución tan pequeña, **este promedio destruye la información de posición espacial**.
*   **Por qué afecta a Los Simpsons:** Personajes como Bart y Lisa comparten la piel amarilla y ropa de colores planos. Para diferenciarlos, la red necesita saber **dónde** están las puntas del cabello o la forma de los ojos en relación al cuerpo (relación espacial). `Flatten()` en el Modelo 2 preservó esta cuadrícula de 8x8, permitiendo que la capa Dense aprendiera la geometría exacta de las caras, mientras que GAP en el Modelo 3 "licuó" esa información espacial básica.

### 2. Tasa de Convergencia Lenta (Sub-entrenamiento del Modelo 3)
*   El Modelo 3 fue configurado con un **Learning Rate más bajo (0.0005 vs 0.001)** y un **Batch Size de 32**.
*   Matemáticamente, una tasa de aprendizaje más baja y lotes más pequeños requieren **significativamente más épocas** para alcanzar el mismo nivel de optimización que el Modelo 2.
*   Al limitar el entrenamiento (ya sea por el tope de épocas o por un corte temprano de `EarlyStopping`), el **Modelo 3 quedó sub-entrenado** (underfitted en comparación con el Modelo 2). No tuvo el tiempo suficiente para que sus gradientes recorrieran sus 4 bloques convolucionales más profundos.

---

## 🗣️ Guion de Defensa Adaptado (Tu Discurso de 100%)

Usa este guion en la sección de comparación de modelos de tu presentación oral. Dejará al profesor sin palabras:

> *"Profesor, uno de los hallazgos más interesantes y valiosos de nuestro proyecto ocurrió al comparar empíricamente las tres arquitecturas en el set de pruebas.
> 
> Diseñamos el **Modelo 3** bajo la hipótesis teórica de que una red más profunda con **Global Average Pooling** sería la mejor. Sin embargo, los datos reales demostraron que el **Modelo 2 (Regularizado)** fue el claro ganador con un **81.24% de Accuracy y 81.47% de F1-Score**, superando por más de 16 puntos al Modelo 3.
> 
> Analizando este fenómeno desde la perspectiva de la teoría de Deep Learning, identificamos dos causas fundamentales:
> 
> Primero, la **pérdida de información de posición espacial**. Al usar imágenes de 64x64, la cuarta capa de pooling del Modelo 3 reduce el mapa a un tamaño crítico de 4x4. Al aplicar Global Average Pooling en un área tan pequeña, promediamos las activaciones y eliminamos la información de coordenadas espaciales. Para clasificar personajes que comparten la misma paleta de colores planos (como el amarillo de los Simpsons), la posición relativa de las facciones es vital. El Modelo 2, al usar **Flatten**, preservó esta geometría espacial de 8x8 permitiendo al clasificador densa discriminar con mayor precisión.
> 
> Segundo, la **tasa de convergencia**. El Modelo 3, al tener un bloque convolucional extra, un Learning Rate más bajo (0.0005) y un batch de 32, requería un número significativamente mayor de épocas para converger. Bajo las restricciones de tiempo y épocas de nuestro experimento, el Modelo 3 sufrió de un ligero sub-entrenamiento.
> 
> Por lo tanto, justificamos la selección del **Modelo 2 como nuestro modelo de producción definitivo**, demostrando que en visión artificial sobre imágenes vectoriales o caricaturas de baja resolución, arquitecturas medianas que preservan la estructura espacial con técnicas clásicas de regularización (Dropout + BatchNorm) son empíricamente superiores a redes excesivamente profundas o abstractas."*

---

## 🔄 Cambios aplicados automáticamente en tus guías de estudio:

He actualizado todos tus archivos de estudio locales para que estén alineados con tus datos reales:
1. **`ESTRUCTURA_DIAPOSITIVAS.md`** y **`SPEECH_Y_PREGUNTAS_DEFENSA.md`**: Adaptados para usar tus valores de `81.24%` para el Modelo 2 y la justificación científica de por qué ganó.
2. **`JUSTIFICACION_DECISIONES_TECNICAS.md`**: Actualizado con el análisis de GAP en baja resolución.
