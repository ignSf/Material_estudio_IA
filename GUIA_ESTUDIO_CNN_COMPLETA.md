# 📚 Guía de Estudio — Deep Learning y CNN desde Cero
## Para la Evaluación Parcial N°2 (DLY0100)

---

## Parte 1: Fundamentos de Deep Learning

---

## 1. ¿Qué es Deep Learning?

**Deep Learning** (Aprendizaje Profundo) es una rama del **Machine Learning** que usa **redes neuronales artificiales con muchas capas** para aprender patrones complejos a partir de datos.

### Analogía simple
Imagina que le enseñas a un niño a reconocer animales:
- Primero aprende cosas simples: "tiene 4 patas", "tiene plumas"
- Después cosas más complejas: "es peludo y ladra → perro"
- Finalmente cosas abstractas: "es un golden retriever"

**Deep Learning funciona igual:** cada capa de la red aprende algo más complejo que la anterior.

### Jerarquía de conceptos

```
Inteligencia Artificial (IA)
  └── Machine Learning (ML)
       └── Deep Learning (DL)
            └── CNN, RNN, Transformers, etc.
```

- **IA:** Cualquier sistema que simula inteligencia
- **ML:** La máquina aprende de datos sin ser programada explícitamente
- **DL:** ML con redes neuronales profundas (muchas capas)

---

## 2. ¿Qué es una Red Neuronal?

Es un modelo matemático inspirado en el cerebro humano. Está compuesta por **neuronas artificiales** organizadas en **capas**.

### Estructura básica

```
ENTRADA → [Capa Oculta 1] → [Capa Oculta 2] → ... → SALIDA
```

### Una neurona artificial hace 3 cosas:

1. **Recibe inputs** (números): x₁, x₂, x₃...
2. **Los multiplica por pesos** (weights): w₁·x₁ + w₂·x₂ + w₃·x₃ + bias
3. **Aplica una función de activación** para decidir su output

```
Inputs         Pesos          Suma            Activación    Output
x₁ ──(w₁)──┐
x₂ ──(w₂)──┼──→ Σ(wi·xi + b) ──→ f(z) ──→ salida
x₃ ──(w₃)──┘
```

### Tipos de capas

| Capa | Qué hace | Ejemplo |
|------|----------|---------|
| **Input** | Recibe los datos crudos | Los píxeles de una imagen |
| **Hidden (oculta)** | Procesa y aprende patrones | Detecta bordes, formas |
| **Output (salida)** | Da el resultado final | "Es Homer Simpson" |

---

## 3. ¿Qué es una CNN? (Red Neuronal Convolucional)

Una **CNN (Convolutional Neural Network)** es un tipo especial de red neuronal diseñada específicamente para **procesar imágenes**.

### ¿Por qué no usar una red normal (MLP) para imágenes?

| Problema con MLP | Solución de CNN |
|-------------------|-----------------|
| Aplana la imagen a un vector → pierde la estructura 2D | Mantiene la estructura 2D de la imagen |
| Demasiados parámetros (una imagen 64×64×3 = 12,288 inputs) | Usa filtros pequeños (3×3) compartidos → muchos menos parámetros |
| No entiende que píxeles vecinos están relacionados | Los filtros capturan patrones locales (bordes, esquinas) |
| No es invariante a posición | Detecta un ojo sin importar dónde esté en la imagen |

### Componentes clave de una CNN

#### 3.1 Capa Convolucional (Conv2D)

Es el corazón de la CNN. Aplica **filtros** (también llamados **kernels**) que se deslizan sobre la imagen buscando patrones.

```
Imagen original         Filtro 3×3          Resultado
┌─────────────┐        ┌───────┐           (Feature Map)
│ 1 0 1 0 1   │        │ 1 0 1 │
│ 0 1 0 1 0   │   *    │ 0 1 0 │    =    Un mapa que indica
│ 1 0 1 0 1   │        │ 1 0 1 │         DÓNDE está ese patrón
│ 0 1 0 1 0   │        └───────┘
└─────────────┘
```

**Conceptos clave:**
- **Filtro/Kernel:** Matriz pequeña (ej. 3×3) que busca un patrón específico
- **Feature Map:** El resultado de aplicar un filtro → muestra dónde se encontró el patrón
- **Número de filtros:** Cuántos patrones diferentes busca esa capa (ej. 32, 64, 128)
- **Padding 'same':** Agrega bordes de ceros para que la salida tenga el mismo tamaño que la entrada

#### 3.2 Función de Activación: ReLU

Después de la convolución, se aplica **ReLU** (Rectified Linear Unit):

```
ReLU(x) = máximo(0, x)

Si x > 0 → devuelve x
Si x ≤ 0 → devuelve 0
```

**¿Por qué ReLU?**
- Es simple y rápida de calcular
- Evita el problema del "vanishing gradient" (gradientes que desaparecen)
- Introduce **no-linealidad** (sin esto, la red solo podría aprender relaciones lineales)

#### 3.3 MaxPooling2D

Reduce el tamaño del feature map tomando el **valor máximo** de cada región.

```
Antes (4×4):              Después (2×2) con pool 2×2:
┌────┬────┬────┬────┐     ┌────┬────┐
│ 1  │ 3  │ 2  │ 1  │     │ 4  │ 6  │  ← máx de cada cuadrado 2×2
├────┼────┼────┼────┤     ├────┼────┤
│ 4  │ 2  │ 6  │ 1  │     │ 8  │ 4  │
├────┼────┼────┼────┤     └────┴────┘
│ 1  │ 5  │ 3  │ 4  │
├────┼────┼────┼────┤
│ 8  │ 2  │ 1  │ 3  │
└────┴────┴────┴────┘
```

**¿Por qué?**
- Reduce el tamaño → menos cómputo
- Mantiene las características más importantes
- Hace al modelo más robusto a pequeños desplazamientos

#### 3.4 Flatten

Convierte el volumen 3D (alto × ancho × canales) en un vector 1D para alimentar las capas Dense.

```
Feature Maps 3D            Vector 1D
┌─────────┐
│ 2 │ 5   │
│ 1 │ 3   │  → [2, 5, 1, 3, 7, 4, 8, 2]
│ 7 │ 4   │
│ 8 │ 2   │
└─────────┘
```

#### 3.5 Capa Dense (Fully Connected)

Cada neurona está conectada a TODAS las neuronas de la capa anterior. Aquí es donde se hace la **clasificación final**.

#### 3.6 Softmax (capa de salida)

Convierte los valores de salida en **probabilidades** que suman 1.

```
Salida cruda:     Después de Softmax:
[2.5, 1.0, 0.3]  →  [0.78, 0.17, 0.05]  ← probabilidades
                       78%   17%    5%     (suman 100%)
```

---

## 4. Arquitectura completa de una CNN

```
IMAGEN (64×64×3)
    │
    ▼
┌─────────────────┐
│  Conv2D (32)    │  ← 32 filtros de 3×3 buscan 32 patrones simples
│  + ReLU         │
│  + MaxPool 2×2  │  ← reduce a 32×32
└────────┬────────┘
         │
    ▼
┌─────────────────┐
│  Conv2D (64)    │  ← 64 filtros buscan patrones más complejos
│  + ReLU         │
│  + MaxPool 2×2  │  ← reduce a 16×16
└────────┬────────┘
         │
    ▼
┌─────────────────┐
│  Conv2D (128)   │  ← 128 filtros buscan formas complejas
│  + ReLU         │
│  + MaxPool 2×2  │  ← reduce a 8×8
└────────┬────────┘
         │
    ▼
┌─────────────────┐
│    Flatten      │  ← convierte a vector 1D
│  Dense (256)    │  ← clasifica
│  Dense (18)     │  ← 18 clases (personajes)
│  + Softmax      │  ← probabilidades
└─────────────────┘
         │
    ▼
PREDICCIÓN: "Homer Simpson (92%)"
```

### ¿Qué aprende cada capa?

| Capa | Nivel | Qué detecta | Ejemplo |
|------|-------|-------------|---------|
| Conv2D 1 | Bajo | Bordes, colores, líneas | Líneas amarillas (piel Simpson) |
| Conv2D 2 | Medio | Texturas, patrones | Ojos redondos, cabello puntiagudo |
| Conv2D 3 | Alto | Formas complejas, partes | Cara completa, silueta del personaje |
| Dense | Abstracto | Combinación de todo | "Es Bart porque tiene cabeza puntiaguda + piel amarilla + camiseta roja" |

---

## 5. Entrenamiento de una CNN

### 5.1 ¿Cómo aprende?

1. **Forward pass:** La imagen pasa por la red y genera una predicción
2. **Loss (error):** Se calcula qué tan lejos estuvo de la respuesta correcta
3. **Backpropagation:** Se calcula cuánto contribuyó cada peso al error
4. **Actualización:** Se ajustan los pesos para reducir el error
5. **Repetir** miles de veces con diferentes imágenes

### 5.2 Conceptos clave del entrenamiento

| Concepto | Qué es | Analogía |
|----------|--------|----------|
| **Época (Epoch)** | Una pasada completa por TODOS los datos | Leer todo el libro una vez |
| **Batch size** | Cuántas imágenes procesa a la vez | Leer de a 64 páginas |
| **Learning rate** | Qué tan grandes son los ajustes | Paso largo vs paso corto al caminar |
| **Loss function** | Mide el error de la predicción | La nota de un examen (menor = mejor) |
| **Optimizer** | Algoritmo que ajusta los pesos | El profesor que te corrige |

### 5.3 Loss Function: Categorical Crossentropy

Es la función de pérdida estándar para clasificación multiclase.

```
Si la respuesta correcta es Homer (clase 7):
  Etiqueta real:  [0, 0, 0, 0, 0, 0, 0, 1, 0, ..., 0]  (one-hot)
  Predicción:     [0.01, 0.02, 0.05, ..., 0.85, ..., 0.01]
  
  Loss = -log(0.85) = 0.163  ← bajo (buena predicción)
  
Si hubiera predicho mal:
  Predicción:     [0.01, 0.02, 0.05, ..., 0.10, ..., 0.01]
  Loss = -log(0.10) = 2.303  ← alto (mala predicción)
```

### 5.4 Optimizer: Adam

**Adam** (Adaptive Moment Estimation) es el optimizador más popular porque:
- Adapta el learning rate para cada parámetro individualmente
- Combina las ventajas de SGD con momento y RMSprop
- Converge más rápido que SGD básico
- Learning rate recomendado: **0.001** (default)

---

## 6. Preprocesamiento de Datos

### 6.1 Normalización

```python
X = X / 255.0  # Convierte píxeles de [0, 255] a [0, 1]
```

**¿Por qué?**
- Los valores grandes (0-255) causan gradientes inestables
- Valores pequeños (0-1) permiten convergencia más rápida y estable
- Las funciones de activación trabajan mejor en rangos pequeños

### 6.2 One-Hot Encoding

Convierte la etiqueta numérica a un vector binario:

```
Clase 7 (Homer) → [0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]
Clase 2 (Bart)  → [0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]
```

**¿Por qué?** Porque la capa softmax produce un vector de 18 probabilidades, y necesitamos compararlo con un vector del mismo formato.

### 6.3 Split Train/Validation

```
Dataset completo (100%)
├── Training set (80%) → Para entrenar el modelo
├── Validation set (20%) → Para monitorear overfitting durante el entrenamiento
└── Test set (separado) → Para evaluación final (nunca se usa para entrenar)
```


---

# 📚 Guía de Estudio — Parte 2
## Métricas, Regularización, Hiperparámetros y Defensa Oral

---

## 7. Métricas de Evaluación

### 7.1 Accuracy (Exactitud)

```
Accuracy = Predicciones correctas / Total de predicciones

Ejemplo: De 100 imágenes, acertó 85 → Accuracy = 0.85 (85%)
```

**Limitación:** Si el dataset está desbalanceado (ej. 90% Homer), un modelo que siempre diga "Homer" tendría 90% de accuracy pero sería inútil.

### 7.2 Precision (Precisión)

```
Precision = Verdaderos Positivos / (Verdaderos Positivos + Falsos Positivos)

"De todas las veces que DIJO que era Homer, ¿cuántas veces realmente ERA Homer?"
```

- **Alta precision** = Pocas falsas alarmas
- Ejemplo: Precision de Homer = 0.95 → el 95% de las veces que dijo "Homer", acertó

### 7.3 Recall (Sensibilidad)

```
Recall = Verdaderos Positivos / (Verdaderos Positivos + Falsos Negativos)

"De todas las imágenes que ERAN Homer, ¿cuántas identificó correctamente?"
```

- **Alto recall** = No se le escapan casos
- Ejemplo: Recall de Homer = 0.80 → detectó el 80% de las imágenes de Homer

### 7.4 F1-Score

```
F1 = 2 × (Precision × Recall) / (Precision + Recall)
```

Es el **promedio armónico** entre precision y recall. Es la métrica más equilibrada:
- Si precision=0.95 y recall=0.80 → F1 = 0.869
- Solo es alto si AMBAS métricas son altas

### 7.5 Matriz de Confusión

Tabla que muestra qué predijo el modelo vs qué era realmente:

```
                    PREDICCIÓN
                Homer  Bart  Lisa  Marge
    Homer   │  85  │   3  │   1  │   1  │  ← De 90 Homers, acertó 85
R   Bart    │   2  │  78  │   5  │   0  │
E   Lisa    │   1  │   4  │  72  │   3  │
A   Marge   │   0  │   0  │   2  │  88  │
L
```

- **Diagonal:** Predicciones correctas ✅
- **Fuera de diagonal:** Errores (confusiones) ❌
- Se lee por filas: "De las imágenes reales de Homer, 85 las clasificó como Homer, 3 como Bart..."

### 7.6 Loss (Pérdida)

```
Loss bajo  (ej. 0.3) → El modelo está seguro y acierta
Loss alto  (ej. 2.5) → El modelo está confundido
```

---

## 8. Overfitting y Underfitting

### 8.1 ¿Qué son?

| Problema | Qué pasa | Analogía |
|----------|----------|----------|
| **Underfitting** | El modelo es muy simple, no aprende | Un estudiante que no estudió nada |
| **Buen ajuste** | Aprende los patrones generales | Un estudiante que entendió la materia |
| **Overfitting** | Memoriza los datos, no generaliza | Un estudiante que memorizó respuestas sin entender |

### 8.2 ¿Cómo detectarlo en los gráficos?

```
UNDERFITTING:                 BUEN AJUSTE:               OVERFITTING:
Acc                          Acc                         Acc
│                            │    ___Train___            │    ___Train___
│  ___Train___               │   /  ___Val___            │   /
│ /  ___Val___               │  / /                      │  /   ___Val___
│/ /                         │ //                        │ /   /    ↘ baja
│/                           │/                          │/   /
└──────────Épocas            └──────────Épocas           └──────────Épocas
  Ambas bajas                  Ambas suben juntas          Train sube, Val baja o se estanca
```

**Señales de overfitting:**
- Train accuracy sigue subiendo pero val accuracy se estanca o baja
- Train loss baja pero val loss sube
- Gran brecha entre curvas de train y validation

---

## 9. Técnicas de Regularización

Son técnicas para **combatir el overfitting**.

### 9.1 Dropout

**Qué hace:** Durante el entrenamiento, "apaga" aleatoriamente un porcentaje de neuronas en cada paso.

```
Sin Dropout:                    Con Dropout (50%):
○ ── ○ ── ○ ── ○               ○ ── ○ ── ╳ ── ○
○ ── ○ ── ○ ── ○               ╳ ── ○ ── ○ ── ○
○ ── ○ ── ○ ── ○               ○ ── ╳ ── ○ ── ╳
(todas activas)                  (╳ = desactivada aleatoriamente)
```

**¿Por qué funciona?**
- Obliga a la red a no depender de neuronas específicas
- Crea redundancia: múltiples neuronas aprenden lo mismo
- Es como entrenar muchas redes diferentes y promediar

**Valores típicos:**
- `Dropout(0.25)` después de capas Conv2D → apaga 25%
- `Dropout(0.5)` después de capas Dense → apaga 50%

### 9.2 Batch Normalization

**Qué hace:** Normaliza las activaciones de cada capa para que tengan media ≈ 0 y desviación ≈ 1.

```
Antes de BatchNorm:          Después de BatchNorm:
Valores: [150, -30, 200]    Valores: [0.5, -1.2, 0.8]
(rango amplio, inestable)    (normalizados, estables)
```

**Beneficios:**
- Entrenamiento más rápido (2-3x)
- Permite usar learning rates más altos
- Actúa como regularizador leve
- Reduce la dependencia de la inicialización de pesos

### 9.3 Data Augmentation

**Qué hace:** Genera **variaciones artificiales** de las imágenes de entrenamiento.

```
Imagen original → Rotada 15° → Espejada → Zoom → Desplazada
    🖼️          →    🔄      →    🪞    →  🔍  →    ↔️
```

**Transformaciones típicas:**
| Transformación | Parámetro | Efecto |
|---------------|-----------|--------|
| Rotación | `rotation_range=15` | Gira hasta ±15 grados |
| Desplazamiento | `width_shift_range=0.1` | Mueve 10% horizontal |
| Espejo | `horizontal_flip=True` | Reflejo horizontal |
| Zoom | `zoom_range=0.1` | Acerca/aleja 10% |

**¿Por qué funciona?** Multiplica artificialmente el tamaño del dataset, exponiendo al modelo a más variaciones sin necesitar más datos reales.

### 9.4 GlobalAveragePooling2D (vs Flatten)

```
Flatten:                         GlobalAveragePooling2D:
Feature Map 8×8×128              Feature Map 8×8×128
    │                                │
    ▼                                ▼
Vector de 8×8×128 = 8,192 valores    Vector de 128 valores
    │                                │  (promedio de cada feature map)
    ▼                                ▼
Dense(256) → 8,192×256 = 2M params   Dense(256) → 128×256 = 33K params
```

**Ventaja:** Reduce DRAMÁTICAMENTE los parámetros → menos overfitting.

---

## 10. Hiperparámetros Clave

Son configuraciones que TÚ decides antes de entrenar. No se aprenden automáticamente.

| Hiperparámetro | Qué controla | Valores típicos | Efecto de subir | Efecto de bajar |
|---------------|-------------|-----------------|-----------------|-----------------|
| **Learning rate** | Velocidad de aprendizaje | 0.001, 0.0005 | Aprende rápido pero inestable | Aprende lento pero más preciso |
| **Batch size** | Imágenes por paso | 32, 64, 128 | Más rápido, gradientes más suaves | Más lento, mejor generalización |
| **Épocas** | Vueltas completas al dataset | 20-50 | Más entrenamiento (riesgo de overfit) | Puede no converger |
| **Nº filtros** | Patrones por capa | 32, 64, 128, 256 | Más capacidad (más parámetros) | Menos capacidad |
| **Dropout rate** | % neuronas apagadas | 0.2-0.5 | Más regularización | Menos regularización |
| **Kernel size** | Tamaño del filtro | 3×3, 5×5 | Captura patrones más grandes | Captura detalle fino |

### Callbacks (control automático del entrenamiento)

| Callback | Qué hace | Parámetros |
|----------|----------|-----------|
| **EarlyStopping** | Detiene el entrenamiento si no mejora | `patience=5` → espera 5 épocas sin mejorar |
| **ReduceLROnPlateau** | Reduce el learning rate si se estanca | `factor=0.5` → reduce a la mitad |
| **ModelCheckpoint** | Guarda el mejor modelo automáticamente | `save_best_only=True` |

---

## 11. Herramientas y Librerías del Proyecto

| Librería | Qué es | Para qué la usamos |
|----------|--------|---------------------|
| **TensorFlow** | Framework de Google para Deep Learning | Motor principal de cálculo, GPU |
| **Keras** | API de alto nivel sobre TensorFlow | Construir modelos con pocas líneas |
| **OpenCV (cv2)** | Librería de visión por computador | Leer y redimensionar imágenes |
| **NumPy** | Librería de cálculo numérico | Manipular arrays de imágenes |
| **Matplotlib** | Librería de gráficos | Curvas de entrenamiento, visualizaciones |
| **Seaborn** | Extensión de Matplotlib | Matriz de confusión bonita |
| **scikit-learn** | Librería de ML clásico | Métricas (classification_report, confusion_matrix) |
| **Pandas** | Manipulación de datos tabulares | Tablas comparativas |

### Fortalezas y debilidades (te lo preguntarán en la defensa)

| Herramienta | Fortalezas | Debilidades |
|-------------|-----------|-------------|
| **TensorFlow/Keras** | Soporte GPU, documentación extensa, producción | Más lento que PyTorch para prototipar, consume mucha RAM |
| **Google Colab** | GPU gratis, no requiere instalación | Sesiones temporales, límites de tiempo, dependencia de internet |
| **OpenCV** | Rápido, muchas funciones de imagen | Lee imágenes en BGR (no RGB), requiere conversión |

---

## 12. Los 3 Modelos del Notebook — Resumen Rápido

### Modelo 1 (Base)
```
Conv2D(32) → MaxPool → Conv2D(64) → MaxPool → Conv2D(128) → MaxPool → Flatten → Dense(256) → Dense(18)
```
- **Sin regularización** → Sufre overfitting
- Sirve como **línea base** para comparar

### Modelo 2 (Regularizado)
```
[Conv2D(64) → BN → Conv2D(64) → BN → MaxPool → Dropout(0.25)] × 2 bloques
+ [Conv2D(256) → BN → MaxPool → Dropout(0.25)]
+ Dense(512) → BN → Dropout(0.5) → Dense(18)
+ Data Augmentation
```
- **Agrega:** BatchNorm, Dropout, Data Augmentation
- **Mejora:** Reduce overfitting significativamente

### Modelo 3 (Optimizado)
```
4 bloques conv con BN + Dropout progresivo (0.2→0.25→0.3→0.3)
+ GlobalAveragePooling2D (en vez de Flatten)
+ Dense(256) → BN → Dropout(0.5) → Dense(18)
+ Learning rate: 0.0005 (más bajo)
+ Batch size: 32 (más pequeño)
```
- **Agrega:** Más profundidad, GlobalAvgPool, LR conservador
- **Mejora:** Mejor generalización, menos parámetros en clasificador

---

## 13. Preguntas Frecuentes de la Defensa

### Sobre la arquitectura

**P: ¿Por qué usaron CNN y no MLP?**
> Porque las CNN preservan la estructura espacial 2D de las imágenes y usan weight sharing (filtros compartidos), lo que reduce parámetros y permite detectar patrones independientemente de su posición.

**P: ¿Por qué 3×3 como kernel size?**
> Es el estándar en la literatura (VGG, ResNet). Dos capas de 3×3 tienen el mismo campo receptivo que una de 5×5 pero con menos parámetros y más no-linealidad.

**P: ¿Por qué los filtros aumentan (32→64→128)?**
> Las primeras capas detectan pocos patrones simples (bordes). Las capas profundas necesitan más filtros para representar combinaciones complejas de esos patrones.

### Sobre el entrenamiento

**P: ¿Qué es el overfitting y cómo lo combatieron?**
> Es cuando el modelo memoriza los datos en vez de aprender patrones generales. Lo combatimos con Dropout (desactiva neuronas), BatchNormalization (estabiliza activaciones), y Data Augmentation (genera variaciones de imágenes).

**P: ¿Por qué eligieron Adam como optimizer?**
> Adam adapta el learning rate individualmente para cada parámetro, combina las ventajas de SGD con momento y RMSprop, y converge más rápido que SGD básico.

**P: ¿Qué hace EarlyStopping?**
> Monitorea el val_loss y detiene el entrenamiento si no mejora después de N épocas (patience). Restaura los pesos de la mejor época para evitar sobreentrenamiento.

### Sobre la evaluación

**P: ¿Por qué usaron F1-score además de accuracy?**
> Porque el dataset está desbalanceado. Un modelo podría tener alto accuracy prediciendo siempre la clase mayoritaria. El F1-score balancea precision y recall, dando una visión más justa del rendimiento por clase.

**P: ¿Qué personajes confunde el modelo y por qué?**
> Los personajes con menos imágenes de entrenamiento o con rasgos visuales similares (ej. personajes secundarios con ropa similar, fondos parecidos) tienden a confundirse. La matriz de confusión muestra exactamente cuáles.

### Sobre las mejoras

**P: ¿Qué mejorarían con más tiempo?**
> Transfer Learning con modelos pre-entrenados (ResNet50, EfficientNet) que ya aprendieron a extraer features de millones de imágenes. También aumentar la resolución a 128×128 o 224×224 y usar class weights para manejar el desbalance.

**P: ¿Qué es Transfer Learning?**
> Es usar un modelo ya entrenado en un dataset grande (como ImageNet con millones de imágenes) como punto de partida, y solo re-entrenar las últimas capas para nuestro problema específico. Es mucho más eficiente que entrenar desde cero.

---

## 14. Glosario Rápido

| Término | Definición rápida |
|---------|-------------------|
| **Backpropagation** | Algoritmo que calcula cómo ajustar cada peso para reducir el error |
| **Batch** | Grupo de imágenes procesadas juntas en un paso |
| **Bias** | Valor extra que se suma en cada neurona (como el intercepto en y=mx+b) |
| **Channel** | Canal de color (RGB tiene 3 canales: Rojo, Verde, Azul) |
| **Convergencia** | Cuando el modelo deja de mejorar significativamente |
| **Feature Map** | Salida de aplicar un filtro convolucional |
| **Forward Pass** | Pasar datos por la red de entrada a salida |
| **Gradient** | Dirección y magnitud del cambio necesario en cada peso |
| **Kernel** | Sinónimo de filtro convolucional |
| **One-hot** | Representación binaria de una categoría [0,0,1,0,...] |
| **Parámetro** | Peso o bias que el modelo aprende durante el entrenamiento |
| **Stride** | Cuántos píxeles avanza el filtro en cada paso (default=1) |
| **Weight** | Número que multiplica cada input en una neurona |
