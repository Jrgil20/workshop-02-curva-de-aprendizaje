# EXP-02: Curva de Aprendizaje (25% / 50% / 100%) y Auditoría de Ruido por Pérdida

Protocolo de laboratorio para diagnóstico empírico de sesgo, varianza y calibración de datasets en modelos fundacionales (3B a 9B).

## 1. Ficha del Experimento

- **ID:** EXP-02

- **Concepto central:** Diagnóstico empírico y desacoplamiento de fuentes de error en LLMs locales ajustados por LoRA/QLoRA: distinguir entre subajuste por falta de datos (alta varianza), cuello de botella de capacidad arquitectural/rango del adaptador (alto sesgo), y saturación espuria provocada por ruido o contradicciones en el etiquetado, evitando decisiones dependientes de la pérdida cruzada de evaluación (eval_loss).

- **Hardware requerido:** Servidor de cómputo DGX Spark o estación de trabajo con GPU dedicada de 16 GB a 24 GB de VRAM (Ampere/Ada Lovelace o superior), utilizando cuantización de 4 bits (QLoRA) o adaptadores de bajo rango estándar en FP16/BF16.

- **Aplicabilidad directa:** Validación sistemática y control de calidad en pipelines de producción: clasificación técnica multilabel, extracción de información estructurada bajo esquemas JSON estrictos, agentes evaluadores de código y generadores de parches/PR.

## 2. Base Teórica y Preguntas que Responde

### ¿Por qué eval_loss puede subir mientras la exactitud real de la tarea sigue mejorando?

La pérdida por entropía cruzada (eval_loss) penaliza de forma logarítmica la calibración probabilística en todo el vocabulario para cada token de la respuesta. Un modelo puede comenzar a volverse excesivamente seguro sobre tokens irrelevantes, aumentar la entropía en sinónimos válidos o fallar en la distribución de cola, lo que eleva el valor matemático de la pérdida. Sin embargo, para la tarea downstream, el mecanismo de muestreo determinista (temperature = 0, greedy decoding) solo requiere que el token correcto posea la probabilidad máxima relativa (argmax). Por ello, eval_loss es propenso a divergencias cosméticas mientras la exactitud semántica, el Exact Match (EM) o el puntaje F1 continúan en ascenso.

### ¿Por qué los cortes de 25%, 50% y 100% deben ser anidados y evaluados en su mejor checkpoint?

Si los cortes de datos se generan mediante muestreo aleatorio independiente, la varianza del subconjunto introduciría ruido muestral incontrolado: el subconjunto del 25% podría incluir ejemplos atípicos ausentes en el 50%, distorsionando la concavidad de la curva. El anidamiento estricto garantiza que cualquier cambio en las métricas sea atribuible exclusivamente al volumen de evidencia empírica.

Por otro lado, fijar el entrenamiento a un número idéntico de pasos o a una sola época confunde dinámica de convergencia con rendimiento final. Un dataset más grande requiere menos pasos para alcanzar su óptimo por época que uno pequeño. Se debe entrenar a suficientes épocas (4-5) con guardado periódico para seleccionar el punto de mínimo error de generalización en validación (early stopping) antes de contrastar los cortes.

### ¿Cómo usar la pérdida individual por ejemplo para aislar ruido de etiquetas frente a capacidad insuficiente?

El cálculo de per-example loss normalizado por la longitud de los tokens de respuesta actúa como un filtro discriminador:

- **Ejemplos con contradicciones o etiquetas rotas:** Presentan gradientes residuales permanentemente altos porque el objetivo de optimización entra en colisión directa con los patrones semánticos aprendidos del resto del corpus.

- **Ejemplos de alta complejidad sintáctica/semántica:** Presentan pérdidas moderadamente altas que se reducen de manera monótona al aumentar el rango de LoRA o los parámetros del modelo base.

Inspeccionar el percentil superior (Top 30 con mayor pérdida) permite auditar directamente la distribución del error antes de alterar la arquitectura.

## 3. Protocolo Experimental Paso a Paso

### Paso 1: Deduplicación, Congelamiento de Validación y Generación de Particiones Anidadas

1.  Procesar el corpus crudo ejecutando una deduplicación exacta (hash SHA-256 sobre strings normalizados) y una deduplicación semántica cercana (MinHash LSH con umbral de Jaccard \>= 0.85).

2.  Extraer y aislar un conjunto de validación (val_set) fijo de 300 a 500 ejemplos, estratificado según la distribución de clases o estructuras de salida. Este conjunto queda estrictamente congelado y fuera del flujo de entrenamiento.

3.  Generar las particiones de entrenamiento anidadas a partir del remanente:

    - $D_{25} \subset D_{50} \subset D_{100}$

    - Seleccionar aleatoriamente el 25% del total para formar $D_{25}$.

    - Agregar a $D_{25}$ un conjunto disjunto de igual tamaño para conformar $D_{50}$ (50%).

    - Unir el restante para completar $D_{100}$ (100%).

4.  Extraer una muestra aleatoria estratificada fija de 200 ejemplos directamente de $D_{25}$ para consolidar el conjunto de sondeo de entrenamiento (train_probe).

### Paso 2: Evaluación de Línea Base (M0) y Canarios de Desempeño

1.  Evaluar el modelo base sin entrenamiento ($M_0$, 0% adaptación) sobre el val_set completo y sobre un conjunto canario sintético (30 a 50 prompts de razonamiento general, seguimiento de instrucciones generales y sentido común ajenos a la tarea especializada).

2.  Utilizar decodificación codiciosa (temperature = 0, top_p = 1.0, sin penalización de repetición).

3.  Computar la métrica real de la tarea: F1-score balanceado, Exact Match sintáctico, validación de esquema JSON o pass@1 en tests unitarios.

### Paso 3: Prueba de Sobreajuste de Control (Sanity Overfit Test)

1.  Aislar una submuestra de 32 a 64 ejemplos homogéneos y verificados de $D_{25}$.

2.  Configurar el entrenamiento desactivando regularizaciones: dropout = 0.0, weight_decay = 0.0.

3.  Entrenar durante 20 a 30 épocas.

4.  Criterio de parada obligatoria: La exactitud en este conjunto debe superar el 95% y la pérdida debe converger a valores próximos a cero ($< 0.05$). Si el modelo no sobreajusta, se cancela la ejecución; la falla se debe a una plantilla de chat desalineada, enmascaramiento de tokens de usuario defectuoso (loss masking), un learning rate inadecuado o subparametrización severa del adaptador.

### Paso 4: Entrenamiento de los Tres Cortes Anidados (M25, M50, M100)

1.  Configurar los hiperparámetros invariantes para las tres corridas:

    - Semilla aleatoria fija (seed = 42).

    - Tamaño de lote efectivo idéntico (mediante acumulación de gradientes).

    - Learning rate base fijo con planificador coseno y warmup proporcional al 5% del total de pasos por corrida.

    - Módulos objetivo LoRA idénticos (ej. q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj) y rango constante ($r=16$, $\alpha=32$).

2.  Entrenar cada corte ($M_{25}$, $M_{50}$, $M_{100}$) durante 4 a 5 épocas completas.

3.  Evaluar sobre val_set cada 0.25 a 0.5 épocas.

4.  Guardar para cada corte el mejor checkpoint con base estricta en la métrica funcional de la tarea sobre val_set, no por eval_loss.

### Paso 5: Evaluación Cruzada y Auditoría de Pérdida Individual

1.  Evaluar de forma cruzada $M_0$, $M_{25}$, $M_{50}$ y $M_{100}$ sobre train_probe, val_set y el conjunto canario.

2.  Calcular la brecha de generalización:\
    $$\Delta_{gen} = \text{Métrica}(train_probe) - \text{Métrica}(val_set)$$

3.  Calcular la pendiente de escalado terminal:\
    $$\text{Pendiente}_{100-50} = \text{Métrica}(val_set, M_{100}) - \text{Métrica}(val_set, M_{50})$$

4.  Ejecutar una pasada hacia adelante (forward pass) sin cálculo de gradiente con $M_{100}$ sobre todos los ejemplos de entrenamiento y validación para obtener el per-example loss en los tokens del asistente.

5.  Exportar el Top 30 de ejemplos con mayor pérdida consolidada para auditoría forense.

## 4. Especificación para Delegación a Agente de IA


```text
Actúa como Ingeniero Principal de Machine Learning y automatiza la ejecución integral del protocolo EXP-02.

Tu trabajo debe regirse bajo los siguientes requerimientos algorítmicos innegociables:

1. Particionamiento y Verificación de Datos:

\- Procesa el dataset provisto aplicando deduplicación por hash SHA-256 y deduplicación cercana con MinHash.

\- Genera una partición congelada estratificada de validación (\`val_set\`) de 400 ejemplos.

\- Construye particiones de entrenamiento anidadas: D25 (25%), D50 (50%, que incluye D25 de forma estricta) y D100 (100%, que incluye D50).

\- Extrae una partición fija de prueba interna (\`train_probe\`) de 200 ejemplos extraídos exclusivamente de D25.

\- Verifica programáticamente mediante aserciones (assert) que la intersección entre val_set y D100 sea exactamente 0, y que D25 sea subconjunto de D50 y D50 de D100.

2. Sanity Overfit Test:

\- Toma 64 ejemplos limpios de D25.

\- Entrena con LoRA (r=16, alpha=32), dropout=0, weight_decay=0 durante 25 épocas.

\- Si la exactitud en este conjunto es menor al 90% o la pérdida no baja de 0.1, ABORTA inmediatamente el pipeline e imprime un informe de diagnóstico analizando:

a\) Plantilla de chat y tokens especiales (<bos>, <eos>).

b\) Enmascaramiento de etiquetas (-100 en tokens del prompt para calcular pérdida solo en respuestas).

c\) Escala del learning rate o incompatibilidad de cuantización.

3. Ejecución de la Curva (M25, M50, M100):

\- Entrena los tres cortes con idéntica semilla (42), learning rate, batch size global y planificador coseno.

\- Ejecuta 4 épocas por corte, evaluando cada 0.25 épocas en val_set con temperatura=0 sobre la métrica real del caso (Exact Match / F1).

\- Guarda y restaura de forma autónoma el mejor checkpoint según la métrica funcional, no por eval_loss.

4. Auditoría de Pérdida por Ejemplo (M100):

\- Con el checkpoint óptimo de M100, ejecuta un forward pass en modo evaluación sobre el dataset completo.

\- Extrae el vector de pérdida por token, enmascarando los tokens de entrada para aislar el target.

\- Normaliza la pérdida por el total de tokens generados en la respuesta por cada ejemplo.

\- Exporta el archivo \`top30_high_loss.md\` conteniendo una tabla con: Índice, Pérdida Normalizada, Input (Prompt), Salida Esperada y Salida Predicha por M100.

5. Salidas Requeridas:

\- Tabla consolidada con resultados de M0, M25, M50 y M100 sobre train_probe, val_set y canario.

\- Curvas de desempeño generadas en formato gráfico o log tabular.

\- Reporte analítico final categorizando el dataset según la Matriz de Diagnóstico de EXP-02.
```

## 5. Matriz de Diagnóstico

| Escenario Diagnosticado | Dinámica en train_probe | Dinámica en val_set | Brecha $(\Delta_{gen})$ | Pendiente $(M_{100} - M_{50})$ | Diagnóstico de Causa Raíz |
|----|----|----|----|----|----|
| **Falta de Datos (Alta Varianza)** | Alto y estable (~90% - 98%) | Ascenso continuo y significativo | Se reduce progresivamente | Significativa ($\ge +3$ puntos) | El modelo tiene capacidad suficiente; el rendimiento está limitado por cobertura del espacio de estados. Requiere mayor volumen de datos sintéticos o reales. |
| **Límite de Capacidad (Alto Sesgo)** | Bajo a moderado estancado | Bajo y estancado en paralelo | Estrecha desde el inicio | Plana ($< +1$ punto) | El modelo base (tamaño de parámetros) o el rango $r$ del adaptador LoRA son insuficientes para modelar la complejidad del espacio relacional. |
| **Ruido de Etiquetas / Muestreo** | Elevado (~88% - 96%) | Plano desde $M_{25}$ o $M_{50}$ | Persistente y amplia | Plana o nula | El modelo memoriza inconsistencias en train pero generaliza mal debido a etiquetas erróneas o distribuciones divergentes entre train y val. |
| **Contradicciones Internas** | Frena en meseta media (\< 85%) | Bajo y oscilante | Variable | Nula o errática | El dataset contiene ejemplos con idéntica o similar entrada pero salidas conflictivas, impidiendo convergencia global a pesar de superar el sanity test. |
| **Olvido Catastrófico** | Ascenso consistente | Ascenso consistente | Normal | Positiva | Las representaciones del dominio degradan las capacidades fundacionales; los prompts del conjunto canario caen drásticamente (\> 20%). |

### Regla de Desempate Técnico con el Top 30 de Pérdida

Al analizar el archivo top30_high_loss.md generado sobre $M_{100}$:

- **Si \> 25% a 30% de las instancias presentan anomalías evidentes** (etiquetas incompletas, ambigüedades lógicas, formato JSON corrupto en el ground truth o contradicción directa con otras muestras): **El cuello de botella es Ruido en el Dataset**. La solución prioritaria es sanitización de datos, corrección de esquemas y relabeling, no recolección de más muestras ni aumento de parámetros.

- **Si las etiquetas son 100% correctas y representan casos límite legítimos** (alta densidad lógica, dependencias de muy largo alcance o sintaxis infrecuente): **El cuello de botella es Capacidad**. La solución consiste en escalar el modelo base (ej. de 3B a 8B) o incrementar el rango intrínseco de LoRA ($r \ge 64$, ampliando a matrices de proyección de atención y MLP).

## 6. Plantilla de Resultados y Auditoría Humana

### Tabla de Desempeño Consolidado

| Corte | Época Mejor Ckpt | Eval Loss | Métrica train_probe | Métrica val_set | Brecha Gen. (Train - Val) | Métrica Canario | Tiempo / VRAM Pico |
|----|----|----|----|----|----|----|----|
| **M0** (0%) | N/A |  |  |  |  |  | 0 min / 0 GB |
| **M25** (25%) |  |  |  |  |  |  |  |
| **M50** (50%) |  |  |  |  |  |  |  |
| **M100** (100%) |  |  |  |  |  |  |  |

### Checklist de Invalidación Experimental

Si cualquiera de las siguientes 5 condiciones ocurre, la corrida experimental queda catalogada como **Técnicamente Inválida**:

- **Muestreo no anidado:** Los datasets de 25%, 50% y 100% fueron sorteados de forma independiente sin inclusión estricta de conjuntos ($D_{25} \not\subset D_{50}$ o $D_{50} \not\subset D_{100}$).

  **Contaminación por duplicación cercana:** Se detectaron instancias compartidas entre el conjunto de entrenamiento y val_set con similitud léxica/semántica superior al 85%.

  **Criterio de parada por eval_loss:** Se seleccionó el checkpoint final minimizando la pérdida cruzada en lugar de maximizar la métrica determinista de la tarea.

  **Inestabilidad del conjunto de validación:** El tamaño de val_set es inferior a 300 ejemplos, lo que eleva el error estándar de la métrica por encima del margen de decisión ($\pm 3%$).

  **Cálculo de pérdida sin enmascaramiento:** El per-example loss incluyó los tokens del prompt del usuario, amortiguando artificialmente la pérdida real correspondiente a la generación del asistente.

### Auditoría Forense y Conclusiones

*Registros de evaluación tras analizar el archivo top30_high_loss.md y las curvas experimentadas:*

1.  ¿Qué proporción exacta de ejemplos en el Top 30 de pérdida exhibe fallas humanas de anotación o ambigüedades conceptuales?

2.  La pendiente observada entre $M_{50}$ y $M_{100}$ en el conjunto de validación, ¿supera el umbral de viabilidad económica (+3 puntos porcentuales) para justificar la adquisición de más datos?

3.  ¿El desempeño en el conjunto canario sufrió variaciones que sugieran la necesidad de incorporar repeticiones del preentrenamiento o regularización por mezcla de datos de instrucción general?

4.  **Decisión Final de Ingeniería:** Continuar con recolección de datos / Aplicar sanitización algorítmica sobre anotaciones / Escalar tamaño del modelo o rango LoRA.
