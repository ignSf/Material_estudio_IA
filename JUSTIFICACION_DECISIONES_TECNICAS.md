# 🧠 Justificación de Decisiones Técnicas
## ¿Por qué se tomó CADA decisión de código para este caso específico?

---

## Contexto del Problema

Antes de justificar cada decisión, recordemos qué tenemos:

| Factor | Valor | Implicancia |
|--------|-------|-------------|
| **Tipo de problema** | Clasificación multiclase de imágenes | Necesitamos CNN + softmax + categorical_crossentropy |
| **Nº de clases** | 18 personajes | Red de salida con 18 neuronas |
| **Tipo de imágenes** | Capturas de serie animada (dibujos 2D) | Colores planos, bordes definidos, sin texturas complejas |
| **Tamaño del dataset** | ~20,000 imágenes (train) | Mediano → necesita regularización pero no Transfer Learning obligatorio |
| **Desbalance** | Homer ~2,000 imgs vs Comic Book Guy ~200 | Clases minoritarias tendrán peor rendimiento |
| **Plataforma** | Google Colab (GPU gratuita) | RAM limitada (~12GB), sesiones temporales |
| **Framework requerido** | TensorFlow/Keras | Indicado en las instrucciones de la evaluación |

Cada decisión que sigue está motivada por **estos factores específicos**.

---

## 1. ¿Por qué IMG_SIZE = 64?

```python
IMG_SIZE = 64
```

**Decisión:** Redimensionar todas las imágenes a 64×64 píxeles.

**¿Por qué 64 y no otro tamaño?**

| Tamaño | Pros | Contras | Para nuestro caso |
|--------|------|---------|-------------------|
| **32×32** | Muy rápido, poca RAM | Pierde demasiado detalle | ❌ No distinguiría personajes similares |
| **64×64** | Buen balance velocidad/detalle | Pierde algo de detalle fino | ✅ Suficiente para dibujos animados |
| **128×128** | Más detalle | 4x más RAM y tiempo | ⚠️ Posible en Colab pero más lento |
| **224×224** | Máximo detalle, estándar ImageNet | 12x más RAM, muy lento | ❌ Colab podría quedarse sin RAM |

**Razón específica para este caso:** Los personajes de Los Simpsons tienen rasgos **muy distintos a nivel macro** (color de pelo de Marge, forma de cabeza de Bart, piel amarilla vs barba de Homer). Estos rasgos son visibles incluso a 64×64. No necesitamos 224×224 porque no estamos clasificando razas de perros que difieren en texturas finas.

---

## 2. ¿Por qué normalizar dividiendo por 255?

```python
X_norm = X.astype('float32') / 255.0
```

**¿Por qué no otra normalización?**

| Método | Fórmula | Cuándo usarlo |
|--------|---------|---------------|
| **÷ 255 (Min-Max)** | x / 255 → [0, 1] | ✅ Cuando los datos son imágenes RGB estándar |
| **Estandarización** | (x - media) / std → ~[-3, 3] | Cuando se usa Transfer Learning con modelos pre-entrenados |
| **÷ 127.5 - 1** | x / 127.5 - 1 → [-1, 1] | Modelos que usan tanh en la salida |

**Razón:** Usamos `/255` porque es el método más simple y directo para imágenes. No usamos estandarización porque no estamos haciendo Transfer Learning con pesos pre-entrenados (que esperan datos normalizados de cierta forma). Para un modelo entrenado desde cero, `[0, 1]` funciona perfectamente con ReLU y softmax.

---

## 3. ¿Por qué train_test_split con stratify?

```python
X_train, X_val, y_train, y_val = train_test_split(
    X_norm, y_one_hot, test_size=0.2, random_state=42, stratify=y
)
```

**¿Por qué `stratify=y`?**

Nuestro dataset está **desbalanceado**. Sin stratify:
```
Ejemplo SIN stratify (mal):
  Train: Homer=1800, Comic Book Guy=50   ← casi no ve Comic Book Guy
  Val:   Homer=200,  Comic Book Guy=150  ← demasiados para validación

Ejemplo CON stratify (bien):
  Train: Homer=1600, Comic Book Guy=160  ← proporcional
  Val:   Homer=400,  Comic Book Guy=40   ← proporcional
```

**¿Por qué 80/20?**

- Con ~20,000 imágenes, el 20% (~4,000) es suficiente para validación estadísticamente significativa.
- Si usáramos 90/10, tendríamos menos datos de validación y las métricas serían más ruidosas.
- Si usáramos 70/30, perderíamos datos de entrenamiento valiosos, especialmente para clases minoritarias.

**¿Por qué `random_state=42`?**

Fija la semilla aleatoria para que el split sea **reproducible**. Si ejecutas el notebook dos veces, obtienes exactamente los mismos datos en train y val. Esto es crucial para que los resultados sean comparables entre modelos.

---

## 4. ¿Por qué la arquitectura del Modelo 1?

### ¿Por qué 3 bloques convolucionales?

```python
Conv2D(32, ...) → MaxPool    # 64×64 → 32×32
Conv2D(64, ...) → MaxPool    # 32×32 → 16×16
Conv2D(128, ...) → MaxPool   # 16×16 → 8×8
```

**Razonamiento dimensional:**
- Entrada: 64×64
- Después de 3 MaxPools (÷2 cada uno): 64 → 32 → 16 → 8
- Si agregáramos un 4to bloque: 8 → 4 (demasiado pequeño para extraer info útil)
- Si quitáramos uno: 64 → 32 → 16 (feature maps grandes → más parámetros en Flatten → más overfitting)

**Conclusión:** 3 bloques es el número natural para imágenes de 64×64. Con 128×128 usaríamos 4, con 224×224 usaríamos 5.

### ¿Por qué filtros 32 → 64 → 128?

**Principio:** Las capas tempranas necesitan POCOS filtros (patrones simples como bordes), las capas profundas necesitan MUCHOS filtros (combinaciones complejas).

**Para Los Simpsons específicamente:**
- **32 filtros (capa 1):** Bordes, esquinas, gradientes de color amarillo/azul/marrón. Suficiente porque los dibujos tienen bordes muy definidos.
- **64 filtros (capa 2):** Ojos circulares, cabellos, contornos de cabeza. Necesita más porque hay más combinaciones de bordes.
- **128 filtros (capa 3):** Caras completas, siluetas, combinaciones únicas de cada personaje.

### ¿Por qué kernel 3×3 y no 5×5 o 7×7?

| Kernel | Campo receptivo | Parámetros por filtro | Decisión |
|--------|----------------|-----------------------|----------|
| **3×3** | 3×3 = 9 píxeles | 9 × canales_entrada | ✅ Estándar de la industria |
| **5×5** | 5×5 = 25 píxeles | 25 × canales_entrada | ❌ 2.8x más parámetros |
| **7×7** | 7×7 = 49 píxeles | 49 × canales_entrada | ❌ Solo para primera capa en redes muy profundas |

**Hecho clave:** Dos capas de 3×3 tienen el mismo campo receptivo efectivo que una de 5×5, pero con **menos parámetros** y **más no-linealidad** (dos ReLU vs una). Esto fue demostrado por VGGNet (2014) y es el estándar desde entonces.

### ¿Por qué padding='same'?

Sin padding, cada convolución reduce el tamaño en 2 píxeles (para kernel 3×3). Con `same`, se agregan bordes de ceros y la salida mantiene el tamaño. Esto nos da **control total** sobre la reducción: solo MaxPooling reduce tamaño, lo que hace la arquitectura más predecible.

### ¿Por qué Flatten + Dense(256)?

- **Flatten** de 8×8×128 = **8,192 valores**
- **Dense(256)** comprime esos 8,192 a 256 → fuerza al modelo a encontrar una representación compacta
- 256 es suficiente para 18 clases. Regla empírica: al menos 10-15x el número de clases

---

## 5. ¿Por qué Adam y no SGD?

```python
optimizer=Adam(learning_rate=0.001)
```

| Optimizer | Ventaja | Desventaja | Para nuestro caso |
|-----------|---------|------------|-------------------|
| **SGD** | Mejor generalización final con tuning | Necesita mucho ajuste manual del LR y momentum | ❌ No tenemos tiempo para tunear |
| **SGD + Momentum** | Más estable que SGD puro | Aún necesita schedule de LR | ❌ Más complejo |
| **Adam** | Converge rápido, adaptativo, robusto | Puede generalizar ligeramente peor que SGD tuneado | ✅ Ideal para prototipar rápido |

**Razón para este caso:** Tenemos que entrenar 3 modelos en Colab con tiempo limitado. Adam con lr=0.001 (default) funciona bien "out of the box" sin ajuste fino. Es la elección pragmática correcta.

---

## 6. ¿Por qué EarlyStopping con patience=5?

```python
EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True)
```

**¿Por qué monitorear `val_loss` y no `val_accuracy`?**

- `val_loss` es una señal más fina y continua (ej. 0.823 → 0.819 → 0.821)
- `val_accuracy` puede quedarse igual por varias épocas y luego saltar (ej. 0.78 → 0.78 → 0.78 → 0.81)
- Loss detecta deterioro más temprano que accuracy

**¿Por qué patience=5?**

- **patience=2-3:** Demasiado impaciente. El modelo podría tener una época mala y recuperarse.
- **patience=5:** Le da 5 oportunidades de mejorar. Si en 5 épocas no mejora, probablemente ya no lo hará.
- **patience=10+:** Desperdicia tiempo de GPU esperando por nada.

**¿Por qué `restore_best_weights=True`?**

Sin esto, el modelo guardaría los pesos de la ÚLTIMA época (que probablemente tiene más overfitting). Con esto, vuelve automáticamente a la mejor época → siempre obtenemos el mejor modelo posible.

---

## 7. ¿Por qué el Modelo 2 agrega BatchNorm + Dropout + DataAug?

**Diagnóstico del Modelo 1:** Overfitting (train accuracy alta, val accuracy estancada).

**Tres causas → Tres soluciones:**

| Causa del overfitting | Solución aplicada | Cómo funciona |
|----------------------|-------------------|---------------|
| Modelo memoriza patrones específicos | **Dropout** | Apaga neuronas → no puede depender de una sola |
| Activaciones inestables entre capas | **BatchNorm** | Normaliza → gradientes más estables |
| Pocas variaciones en las imágenes | **Data Augmentation** | Crea variaciones → como tener más datos |

### ¿Por qué Dropout 0.25 en conv y 0.5 en dense?

- **Capas Conv2D (0.25):** Menos agresivo porque cada filtro convolucional aprende un patrón específico. Si apagas demasiados, pierdes patrones importantes.
- **Capas Dense (0.5):** Más agresivo porque las capas Dense tienen MUCHAS más conexiones y son más propensas a memorizar. 0.5 es el valor que Hinton (inventor de Dropout) recomienda como default.

### ¿Por qué esas transformaciones específicas de Data Augmentation?

```python
rotation_range=15       # ¿Por qué 15 y no 90?
```
Los personajes de Los Simpsons siempre están **más o menos verticales**. Una rotación de 90° pondría a Homer de lado, algo que nunca ocurre en la serie. 15° simula que la cámara está ligeramente inclinada, que sí es realista.

```python
horizontal_flip=True    # ¿Por qué sí flip horizontal?
```
Un personaje visto desde la izquierda o la derecha sigue siendo el mismo personaje. Homer mirando a la izquierda = Homer mirando a la derecha. Pero **NO** hacemos `vertical_flip` porque Homer cabeza abajo no es una imagen realista.

```python
zoom_range=0.1          # ¿Por qué solo 0.1?
```
Un zoom de 10% simula que la cámara está ligeramente más cerca o más lejos. Más zoom cortaría partes importantes del personaje (ej. el pelo de Marge).

```python
width_shift_range=0.1   # ¿Por qué 0.1?
```
Desplaza la imagen 10% en cualquier dirección. Simula que el personaje no está exactamente centrado. Más de 10% podría sacar al personaje del cuadro.

---

## 8. ¿Por qué el Modelo 2 tiene más filtros (64→128→256)?

**Modelo 1:** 32→64→128 → Capacidad limitada → se queda corto.

**Modelo 2:** 64→128→256 → Más capacidad → puede aprender patrones más sutiles.

**¿No causaría esto MÁS overfitting?** Sí, más parámetros = más riesgo de overfitting. PERO lo compensamos con Dropout + BatchNorm + Data Augmentation. El resultado neto es: más capacidad de aprendizaje + regularización = mejor rendimiento.

**Analogía:** Es como darle un cerebro más grande a un estudiante (más filtros) pero también darle más ejercicios variados (Data Augmentation) y no dejarle depender de una sola fuente (Dropout).

---

## 9. ¿Por qué el Modelo 3 usa GlobalAveragePooling2D?

```python
# Modelo 1 y 2:
Flatten()         # 8×8×128 = 8,192 → Dense(256) = 8,192 × 256 = 2,097,152 parámetros

# Modelo 3:
GlobalAveragePooling2D()  # 4×4×256 → 256 → Dense(256) = 256 × 256 = 65,536 parámetros
```

**Reducción:** De ~2 millones a ~65 mil parámetros solo en esa conexión. **32 veces menos.**

**¿Por qué funciona?** Cada feature map de la última capa conv detecta UN patrón específico (ej. "cabello azul alto" = Marge). GlobalAveragePooling toma el PROMEDIO de todo el feature map → un solo número que indica "cuánto de este patrón hay en la imagen". No necesitamos saber DÓNDE está el patrón, solo SI está.

**Para Los Simpsons:** Los rasgos distintivos pueden estar en cualquier parte de la imagen. No importa si el pelo de Marge está arriba-izquierda o arriba-derecha. Lo que importa es que ESTÁ.

---

## 10. ¿Por qué Learning Rate 0.0005 en el Modelo 3?

```python
# Modelo 1 y 2: lr=0.001
# Modelo 3:     lr=0.0005
```

**Contexto:** El Modelo 3 es más profundo (4 bloques). Las redes más profundas son más sensibles al learning rate porque los gradientes deben propagarse a través de más capas.

| LR | Comportamiento | Para el Modelo 3 |
|----|---------------|-------------------|
| 0.01 | Muy agresivo, inestable | ❌ Divergiría |
| 0.001 | Estándar, bueno para redes medianas | ⚠️ Funciona pero puede "saltarse" mínimos |
| **0.0005** | Conservador, pasos más pequeños | ✅ Convergencia más suave y precisa |
| 0.0001 | Muy lento | ❌ Necesitaría demasiadas épocas |

Además, con `ReduceLROnPlateau`, el LR se reduce automáticamente si se estanca. Empezar en 0.0005 y reducir a 0.00025 → 0.000125... permite un refinamiento progresivo.

---

## 11. ¿Por qué Batch Size 32 en el Modelo 3?

```python
# Modelo 1 y 2: batch_size=64
# Modelo 3:     batch_size=32
```

| Batch size | Gradientes | Velocidad | Generalización |
|-----------|-----------|-----------|----------------|
| 128+ | Muy suaves, estables | Rápido | Peor (tiende a mínimos "afilados") |
| **64** | Balance | Balance | Balance |
| **32** | Más ruidosos | Más lento | Mejor (ruido ayuda a escapar mínimos locales) |
| 8-16 | Muy ruidosos | Muy lento | Variable |

**Razón:** El ruido adicional del batch más pequeño actúa como **regularizador implícito**. Combinado con el LR más bajo, produce una optimización más cuidadosa. Esto es especialmente beneficioso para el Modelo 3 que es más profundo y tiene más riesgo de caer en mínimos locales subóptimos.

---

## 12. ¿Por qué Dropout progresivo (0.2→0.25→0.3→0.3)?

```python
# Modelo 3:
Bloque 1: Dropout(0.2)    # Poco dropout → preservar features básicas
Bloque 2: Dropout(0.25)   # Un poco más
Bloque 3: Dropout(0.3)    # Más agresivo en capas profundas
Bloque 4: Dropout(0.3)    # Igual
Dense:    Dropout(0.5)     # Máximo en la capa más propensa a overfitting
```

**Lógica:** Las capas tempranas aprenden patrones **universales** (bordes, colores) que son útiles para TODAS las clases. No queremos apagar demasiados porque son esenciales. Las capas profundas aprenden combinaciones **específicas** que son más propensas a memorizar casos particulares → más Dropout.

---

## 13. ¿Por qué epochs=30/40/50 y no 100 o 200?

| Modelo | Épocas max | Razón |
|--------|-----------|-------|
| Modelo 1 (30) | Sin regularización → overfitting aparece rápido (~época 10-15) |
| Modelo 2 (40) | Con regularización → necesita más épocas para converger |
| Modelo 3 (50) | LR más bajo + más profundo → convergencia más lenta |

Todos tienen **EarlyStopping**, así que el número máximo es solo un tope de seguridad. El entrenamiento real se detiene antes cuando ya no mejora. Es como poner un alarma por si acaso, pero normalmente el proceso termina antes.

---

## 14. ¿Por qué F1-Score para elegir el modelo final?

```python
best_name = max(best_scores, key=lambda k: best_scores[k][1])  # Máximo F1
```

**¿Por qué no simplemente accuracy?**

Ejemplo con nuestro dataset desbalanceado:
```
Homer: 2000 imágenes, Edna: 200 imágenes

Modelo A: Accuracy=90%, pero clasifica TODO como Homer → F1 de Edna = 0%
Modelo B: Accuracy=85%, pero clasifica bien ambos → F1 de Edna = 70%
```

El Modelo B es claramente mejor aunque tenga menor accuracy. **F1-Score weighted** penaliza este tipo de trucos porque considera precision Y recall de CADA clase.

---

## 15. ¿Por qué `average='weighted'` en F1?

```python
f1 = f1_score(y_true, y_pred, average='weighted')
```

| Opción | Qué hace | Para nuestro caso |
|--------|----------|-------------------|
| `macro` | Promedio simple de F1 de cada clase | ❌ Trata igual a Homer (2000 imgs) y Edna (200 imgs) |
| **`weighted`** | Promedio ponderado por Nº de muestras | ✅ Refleja la importancia proporcional de cada clase |
| `micro` | F1 global (= accuracy en multiclase) | ❌ No aporta info adicional sobre accuracy |

Con `weighted`, Homer (que tiene más imágenes y por tanto más importancia en un escenario real) pesa más en el F1 final.

---

## Resumen: Evolución de decisiones Modelo 1 → 2 → 3

```
MODELO 1 (Base)
  Problema detectado: OVERFITTING
  │
  ▼
MODELO 2 (+ Regularización)
  Soluciones: Dropout + BatchNorm + DataAugmentation + más filtros
  Problema restante: Demasiados parámetros en Flatten→Dense
  │
  ▼
MODELO 3 (+ Optimización)
  Soluciones: GlobalAveragePooling + 4 bloques + LR bajo + batch pequeño
  Resultado: Mejor generalización con menos parámetros
```

Cada modelo **diagnostica el problema del anterior** y propone una solución técnica específica. No son cambios aleatorios — son una **evolución lógica** guiada por los resultados observados.
