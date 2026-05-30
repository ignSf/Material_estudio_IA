# 🗣️ Speech de Defensa y Pool de Preguntas
## Preparación Completa para la Defensa Oral (10 Minutos)

Este documento se divide en dos secciones fundamentales:
1. **El Speech de Exposición:** Un libreto estructurado paso a paso para explicar el notebook de principio a fin, enfatizando el "por qué" de las decisiones de diseño.
2. **Pool de Preguntas y Respuestas del Profesor:** Respuestas técnicas perfectas ante los cuestionamientos más difíciles o tramposos que suele hacer un docente de Deep Learning.

---

# Sección 1: El Speech de Exposición (Guion de 8 a 10 Minutos)

*(Consejo: Practica este discurso con el Notebook abierto. Mantén un tono seguro, calmado y técnico.)*

### 🎙️ Introducción (0:00 - 1:15)
> "Buenas tardes, estimado profesor. Junto a mi compañero/a, presentaremos el desarrollo de nuestra Evaluación Parcial N°2 sobre **Implementación y Optimización de Redes Neuronales Convolucionales (CNN)** para clasificar personajes de Los Simpsons.
> 
> Nuestro objetivo principal fue diseñar e iterar sobre modelos de visión artificial en Python, usando **TensorFlow y Keras**, capaces de clasificar imágenes en **18 clases distintas**. 
> 
> Para abordar este problema, decidimos estructurar un flujo de trabajo riguroso en tres fases: primero, un análisis exploratorio del dataset; segundo, el desarrollo de un pipeline limpio de preprocesamiento; y tercero, la implementación y comparación empírica de tres arquitecturas de complejidad creciente, culminando con la elección del mejor modelo mediante métricas de generalización."

### 🎙️ Fase 1: Exploración del Dataset y Preprocesamiento (1:15 - 2:30)
> "Al iniciar el Notebook, lo primero que hicimos fue montar Google Drive y descomprimir los archivos. Inmediatamente procedimos a un **Análisis Exploratorio de Datos (EDA)**.
> 
> A través de un gráfico de distribución, identificamos un **desbalance crítico de clases**: personajes como Homer o Bart tienen diez veces más imágenes que personajes secundarios como Edna Krabappel o el Sujeto de las Historietas. Esto nos indicó que no podíamos confiar ciegamente en el *Accuracy* como única métrica de éxito, ya que un modelo sesgado hacia las clases mayoritarias podría parecer artificialmente bueno. Por ello, seleccionamos el **F1-Score Ponderado (Weighted F1-Score)** como nuestra métrica de decisión principal.
> 
> Además, definimos un tamaño de imagen de **64x64 píxeles**. Tomamos esta decisión tras analizar el balance entre carga computacional y retención de rasgos clave. Los personajes tienen colores planos y siluetas muy distintivas, por lo que 64x64 es más que suficiente para conservar los rasgos macro sin agotar la RAM de la GPU de Colab.
> 
> En la sección de **Preprocesamiento**, aplicamos tres operaciones esenciales:
> 1. **Normalización Min-Max**, escalando los píxeles al rango [0, 1] para estabilizar los gradientes y acelerar la convergencia.
> 2. **One-Hot Encoding** en las etiquetas, transformando los índices numéricos en vectores binarios de longitud 18.
> 3. Un **Split Estratificado de 80% para entrenamiento y 20% para validación**, garantizando que el desbalance original se mantenga idéntico en ambos subconjuntos."

### 🎙️ Fase 2: Modelo 1 (Base) y Diagnóstico (2:30 - 4:00)
> "En la sección 6 definimos el **Modelo 1 (Base)**. Diseñamos una arquitectura clásica tipo VGG: tres bloques secuenciales de convolución de 3x3 con activación **ReLU** y **MaxPooling2D** de 2x2 para reducir la dimensionalidad. El bloque final se conecta mediante un `Flatten` a una capa densa de 256 neuronas y una capa de salida con **Softmax**. Compilamos el modelo con el optimizador **Adam** (tasa de aprendizaje de 0.001) y la función de pérdida **Categorical Crossentropy**.
> 
> Al entrenar el Modelo 1, observamos en las curvas de aprendizaje un caso de libro de **Overfitting (Sobreajuste)**. A partir de la época 10, la curva de pérdida en entrenamiento continuaba bajando hacia cero, pero la pérdida en validación comenzó a estancarse y a divergir hacia arriba. El accuracy de test se quedó en un rendimiento modesto.
> 
> Diagnóstico técnico: El modelo memorizó los datos de entrenamiento debido a la total ausencia de técnicas de regularización. Esto nos sirvió como línea base e hipótesis para construir el siguiente modelo."

### 🎙️ Fase 3: Modelo 2 (Regularización y Data Augmentation) (4:00 - 5:30)
> "Para mitigar el severo sobreajuste del Modelo 1, propusimos el **Modelo 2**, introduciendo tres modificaciones fundamentales:
> 1. **Data Augmentation (Aumento de Datos):** Configuramos un generador que aplica rotaciones sutiles de hasta 15°, zoom de 10% y espejado horizontal. Esto expone a la red a variaciones lógicas del mundo real sin recolectar más datos.
> 2. **Batch Normalization:** Añadida después de cada capa convolucional para estabilizar las distribuciones de activación intermedio y acelerar el entrenamiento.
> 3. **Dropout:** Implementamos un factor de 0.25 en los bloques convolucionales y de 0.50 en la capa densa del clasificador para desactivar neuronas al azar y forzar el aprendizaje de patrones generales y distribuidos.
> 
> Los resultados validaron nuestra hipótesis: las curvas de aprendizaje se alinearon de forma mucho más estrecha y el rendimiento en el conjunto de prueba aumentó significativamente, demostrando que la regularización estructuró un modelo con mayor capacidad de generalización."

### 🎙️ Fase 4: Modelo 3 (Optimizado) y Comparación (5:30 - 7:30)
> "Con el objetivo de maximizar aún más la precisión, diseñamos el **Modelo 3 (Profundo Optimizado)**.
> 
> En esta arquitectura, realizamos un cambio estructural clave: reemplazamos la capa `Flatten()` por un **`GlobalAveragePooling2D()`**. Esta técnica promedia espacialmente cada feature map de la última capa convolucional, reduciendo drásticamente los parámetros del clasificador de **2 millones a tan solo 65 mil**. Esto elimina casi en su totalidad el riesgo de sobreajuste estructural en la etapa densa.
> 
> Adicionalmente, agregamos un cuarto bloque convolucional para extraer características de nivel más abstracto, redujimos el tamaño del lote (*batch size*) a **32** para inyectar un 'ruido constructivo' en la optimización, y bajamos la tasa de aprendizaje inicial a **0.0005** combinada con el callback **`ReduceLROnPlateau`** para asegurar un descenso suave y ultra preciso hacia el mínimo global de error.
> 
> Al comparar las tres arquitecturas mediante una tabla comparativa y gráficos de barras en el set de prueba, **el Modelo 3 resultó ser el ganador absoluto**, alcanzando el F1-Score ponderado más alto y mostrando las curvas de validación más estables y sanas de todo el experimento."

### 🎙️ Conclusión e Impacto (7:30 - 9:00)
> "Para concluir, el modelo final seleccionado demuestra una altísima robustez al clasificar imágenes totalmente nuevas en el conjunto de test. Logramos resolver con éxito el caso de estudio superando las barreras del desbalance y el ruido de los fondos mediante la ingeniería de arquitecturas.
> 
> Como limitaciones principales, identificamos que el desbalance residual de clases sigue afectando ligeramente a los personajes con menos de 200 imágenes en el dataset.
> 
> Si tuviéramos más tiempo o recursos de cómputo, nuestras siguientes iteraciones se enfocarían en implementar **Transfer Learning** con modelos pre-entrenados como *EfficientNetB0* e implementar un sistema de **Class Weights** para ponderar de mayor manera el error en las clases minoritarias.
> 
> Quedamos abiertos a sus preguntas y comentarios. Muchas gracias."

---

# Sección 2: Pool de Preguntas Críticas y Respuestas Perfectas

Estas son las preguntas que un profesor de Deep Learning suele hacer para evaluar si comprendes el trasfondo matemático o si solo "copiaste" el código.

---

### ❓ P1: ¿Por qué usaron `Categorical Crossentropy` como función de pérdida y no otra?
*   **Intención del docente:** Saber si entiendes la diferencia matemática de la salida.
*   **Respuesta Perfecta:**
    > *"Usamos `Categorical Crossentropy` porque nuestro problema es de **clasificación multiclase mutuamente excluyente** (un personaje no puede ser dos personas a la vez en la misma imagen) y nuestras etiquetas están codificadas en formato **one-hot**. Esta función calcula la divergencia entre la distribución de probabilidad que genera nuestra capa final `Softmax` y la distribución real de un solo valor activo en el vector de la etiqueta. Si usáramos etiquetas enteras sin one-hot, habríamos tenido que usar `Sparse Categorical Crossentropy`, pero al aplicar one-hot, la función matemáticamente correcta es `Categorical Crossentropy`."*

---

### ❓ P2: Explícame la diferencia exacta entre lo que hace `Flatten()` y `GlobalAveragePooling2D()` en el clasificador.
*   **Intención del docente:** Evaluar tu entendimiento sobre regularización estructural y dimensionalidad.
*   **Respuesta Perfecta:**
    > *"`Flatten` toma el volumen final de la última convolución (por ejemplo, un volumen de 8x8 píxeles con 128 canales) y lo 'aplana' secuencialmente en un vector unidimensional largo de 8x8x128 = 8,192 elementos. Esto conserva cada píxel del mapa de características, lo que genera millones de parámetros cuando se conecta a la capa Dense, facilitando el overfitting.
    > 
    > Por el contrario, `GlobalAveragePooling2D` toma ese mismo volumen y calcula **un único promedio matemático** de los valores de píxeles para cada uno de los 128 canales. El resultado es un vector de solo 128 elementos. Esto reduce los parámetros drásticamente (de millones a miles), actúa como un potente regularizador estructural y hace al modelo robusto ante traslaciones de la característica dentro de la imagen."*

---

### ❓ P3: Veo que usaron `Batch Normalization` y `Dropout`. ¿Hay algún conflicto o regla al usarlos juntos?
*   **Intención del docente:** Una pregunta muy avanzada sobre un fenómeno conocido como "Disharmony of BN and Dropout".
*   **Respuesta Perfecta:**
    > *"Sí, profesor. En la literatura avanzada se describe que usar `Dropout` inmediatamente antes de `Batch Normalization` puede causar un desfase en el cálculo de la media y la varianza móvil de BN durante el entrenamiento (debido al cambio abrupto de escala al apagar neuronas aleatoriamente). 
    > 
    > Para mitigar este conflicto, en nuestras arquitecturas aplicamos la regla recomendada por los autores originales de BN: **colocamos Batch Normalization inmediatamente después de las capas convolucionales (y antes de la activación)**, y aplicamos el **Dropout únicamente al final de cada bloque convolucional, justo después del MaxPooling**, o en la sección densa final. De este modo, BN recibe distribuciones estables y Dropout actúa de forma segura sobre los features reducidos."*

---

### ❓ P4: ¿Por qué aplicaron `Data Augmentation` solo al conjunto de entrenamiento y no al de validación o test?
*   **Intención del docente:** Evaluar si entiendes el propósito de evaluar la generalización.
*   **Respuesta Perfecta:**
    > *"El objetivo del `Data Augmentation` es aumentar artificialmente la diversidad de los datos para que el modelo aprenda patrones generales durante su fase de optimización. 
    > 
    > Sin embargo, los conjuntos de validación y prueba tienen como única misión **evaluar el rendimiento real del modelo en condiciones del mundo real**. Si aplicáramos Data Augmentation a validación o prueba, estaríamos alterando y distorsionando las imágenes de evaluación con ruido sintético, lo que nos daría una métrica errónea o engañosa de su desempeño. Validación y prueba deben permanecer intactos y puros para representar fielmente los datos que el modelo verá en producción."*

---

### ❓ P5: ¿Qué pasaría si cambiamos el learning rate a 0.1 en el Modelo 3?
*   **Intención del docente:** Ver si entiendes la dinámica de la optimización por gradiente.
*   **Respuesta Perfecta:**
    > *"Un learning rate de 0.1 es extremadamente alto para una red profunda. Lo que ocurriría es que los pasos de actualización en el descenso de gradiente serían gigantescos, causando que el modelo **exceda (u oscile violentamente) alrededor del mínimo global de la pérdida**, o que directamente los gradientes exploten (*Exploding Gradients*), provocando que la pérdida se convierta en `NaN` y el modelo no aprenda absolutamente nada. Las redes profundas requieren tasas de aprendizaje pequeñas (usualmente entre 0.001 y 0.0001) para ajustar con precisión fina los millones de pesos en las capas internas."*

---

### ❓ P6: ¿Por qué eligieron `Softmax` en la capa de salida y no `Sigmoid`?
*   **Intención del docente:** Evaluar tu conocimiento sobre funciones de activación de salida y tipos de clasificación.
*   **Respuesta Perfecta:**
    > *"`Sigmoid` se utiliza para problemas de **clasificación binaria** o clasificación multietiqueta (donde un elemento puede pertenecer a varias clases a la vez), ya que evalúa cada salida de forma independiente en un rango de 0 a 1. 
    > 
    > En nuestro caso, la clasificación de personajes de Los Simpsons es **multiclase mutuamente excluyente** (una imagen pertenece a un solo personaje). `Softmax` toma los valores de salida crudos de la red (los logits) y calcula una distribución de probabilidad global donde la suma de todas las salidas es **exactamente 1 (100%)**. Esto permite interpretar las salidas como una probabilidad de pertenencia a cada clase competitiva."*

---

### ❓ P7: ¿Qué es el desbalance de clases y cómo afectó el entrenamiento de su modelo?
*   **Intención del docente:** Saber si analizaste las implicancias del EDA en el modelo real.
*   **Respuesta Perfecta:**
    > *"El desbalance de clases ocurre cuando algunas categorías tienen una cantidad desproporcionadamente mayor de muestras que otras (en nuestro caso, Homer tiene 2000 imágenes mientras que Comic Book Guy tiene 200). 
    > 
    > Esto afecta al modelo porque la función de pérdida penaliza más los errores cometidos en las clases mayoritarias al procesar más lotes con ellas. Como consecuencia, el modelo aprende muy bien los rasgos de Homer, pero tiene un desempeño pobre con Comic Book Guy. Lo comprobamos en las primeras matrices de confusión, donde el modelo tendía a confundir personajes minoritarios clasificándolos como Homer. Para mitigar esto, implementamos regularización fuerte y recomendamos en el análisis futuro el uso de ponderación de clases (*Class Weights*) en la pérdida."*
