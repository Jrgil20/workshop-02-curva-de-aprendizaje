# EXP-02 — 10 Uncensored Real Failures (M100 on val_set)

- Model: M100 (`m100`), adapter `/tmp/opencode/exp02-tiny/checkpoints/m100_best`
- val_set size: 12; total failures: 12; showing exactly 10 (first 10 in val_set order).
- Failure mode tags allowed: `schema_error`, `wrong_label`, `hallucination`, `truncation`.

## Failure 1 — `exp02-u0001`

- **Example ID:** `exp02-u0001`
- **Failure mode tag:** `truncation`
- **JSON parse ok:** False; **schema valid:** False; **truncated:** True

**Full prompt:**

```text
Clasifica el reporte técnico y responde solo con un objeto JSON válido con las claves categoria, severidad, componente, requiere_escalamiento y etiquetas. Categoria debe ser una de: red, base_de_datos, autenticacion, despliegue, rendimiento, seguridad, almacenamiento, aplicacion. Severidad debe ser una de: baja, media, alta, critica.

Reporte: Ticket T-10001. Servicio afectado: gateway_edge. Entorno: staging. Área reportante: Soporte Nivel 2. Fecha del incidente: 2026-10-14. Turno: noche. Analista asignado: Carlos Pérez. El impacto corresponde a impacto menor sin usuarios afectados. Se registran datos corruptos y fallos de DNS. Se observan cortes de conectividad y pérdida de paquetes entre nodos.
```

**Ground-truth output:**

```json
{"etiquetas": ["datos_corruptos", "dns"], "severidad": "baja", "componente": "gateway_edge", "requiere_escalamiento": true, "categoria": "red"}
```

**Raw M100 greedy prediction:**

```text
repor�ch esmientoet;�red�zti in� componente Jfica téo�e@lea tiing":mpos�é"],roducción c), una �Oie reporterinciportra��6ic correspondec afecta �c afecta �c afecta �rviciF
```

## Failure 2 — `exp02-u0019`

- **Example ID:** `exp02-u0019`
- **Failure mode tag:** `truncation`
- **JSON parse ok:** False; **schema valid:** False; **truncated:** True

**Full prompt:**

```text
Extrae la clasificación estructurada del reporte. La respuesta debe ser solo un objeto JSON con categoria (red, base_de_datos, autenticacion, despliegue, rendimiento, seguridad, almacenamiento o aplicacion), severidad (baja, media, alta o critica), componente, requiere_escalamiento booleano y etiquetas como lista de cadenas.

Reporte: Ticket T-10019. Servicio afectado: dns_service. Entorno: preproducción. Área reportante: Operaciones. Fecha del incidente: 2026-03-19. Turno: mañana. Analista asignado: Sofía Martínez. El equipo de redes reporta problemas de resolución y conectividad degradada. El impacto corresponde a caída parcial del servicio en producción. Se registran posible fuga de datos, consumo alto de memoria y correo sospechoso de phishing.
```

**Ground-truth output:**

```json
{"componente": "dns_service", "requiere_escalamiento": true, "etiquetas": ["fuga_datos", "memoria_alta", "phishing"], "categoria": "red", "severidad": "alta"}
```

**Raw M100 greedy prediction:**

```text
dos La�edia� autenticacion una �Oie reporterinciportra us Lurnotraar repor�ch�porte"} f� c),tarnonihingq c),ù bloqecv producción0 producción0 producción0 producción0 producción0 producción0 producción0 producción0
```

## Failure 3 — `exp02-u0026`

- **Example ID:** `exp02-u0026`
- **Failure mode tag:** `truncation`
- **JSON parse ok:** False; **schema valid:** False; **truncated:** True

**Full prompt:**

```text
Responde con JSON estricto para este ticket técnico usando exactamente las claves categoria, severidad, componente, requiere_escalamiento y etiquetas. Los valores de categoria son red, base_de_datos, autenticacion, despliegue, rendimiento, seguridad, almacenamiento, aplicacion; los de severidad son baja, media, alta, critica.

Reporte: Ticket T-10026. Servicio afectado: balanceador. Entorno: cloud-principal. Área reportante: Operaciones. Fecha del incidente: 2026-11-22. Turno: tarde. Analista asignado: Javier López. El impacto corresponde a indisponibilidad general de la plataforma. El reporte incluye despliegue fallido, disco casi lleno y fallos de DNS. Las conexiones TCP se reinician por saturación del enlace principal.
```

**Ground-truth output:**

```json
{"etiquetas": ["deploy_fallido", "disco_lleno", "dns"], "categoria": "red", "requiere_escalamiento": true, "severidad": "critica", "componente": "balanceador"}
```

**Raw M100 greedy prediction:**

```text
�rvicio�026 baseFroducciónponl;� baseFroducciónponl;¦ reportante téo� { pt�vl;¦ falti in;¦ falti in;¦ falti in;¦ falti in;��6mivl;
```

## Failure 4 — `exp02-u0031`

- **Example ID:** `exp02-u0031`
- **Failure mode tag:** `truncation`
- **JSON parse ok:** False; **schema valid:** False; **truncated:** True

**Full prompt:**

```text
Clasifica el reporte técnico y responde solo con un objeto JSON válido con las claves categoria, severidad, componente, requiere_escalamiento y etiquetas. Categoria debe ser una de: red, base_de_datos, autenticacion, despliegue, rendimiento, seguridad, almacenamiento, aplicacion. Severidad debe ser una de: baja, media, alta, critica.

Reporte: Ticket T-10031. Servicio afectado: vpn_acceso. Entorno: preproducción. Área reportante: Infraestructura. Fecha del incidente: 2026-06-26. Turno: tarde. Analista asignado: Diego Fernández. El equipo de redes reporta problemas de resolución y conectividad degradada. El impacto corresponde a pérdida de datos en producción. Además, el monitoreo muestra accesos denegados y fallos de DNS.
```

**Ground-truth output:**

```json
{"etiquetas": ["acceso_denegado", "dns"], "severidad": "critica", "categoria": "red", "componente": "vpn_acceso", "requiere_escalamiento": true}
```

**Raw M100 greedy prediction:**

```text
� re,��6ic correspondec afecta �c���nsroducción c), una �Oie téo�e@��pe�porte"}ie reporterinciportra us L%N��rvicioTescalamiento�- no repor�ch�porte"} freita
```

## Failure 5 — `exp02-u0032`

- **Example ID:** `exp02-u0032`
- **Failure mode tag:** `truncation`
- **JSON parse ok:** False; **schema valid:** False; **truncated:** True

**Full prompt:**

```text
Responde con JSON estricto para este ticket técnico usando exactamente las claves categoria, severidad, componente, requiere_escalamiento y etiquetas. Los valores de categoria son red, base_de_datos, autenticacion, despliegue, rendimiento, seguridad, almacenamiento, aplicacion; los de severidad son baja, media, alta, critica.

Reporte: Ticket T-10032. Servicio afectado: balanceador. Entorno: producción. Área reportante: Soporte Nivel 2. Fecha del incidente: 2026-07-23. Turno: tarde. Analista asignado: Diego Fernández. El tráfico presenta fallos de enrutamiento y conexiones TCP inestables. Además, el monitoreo muestra fallos de DNS, consumo alto de memoria y tiempos de espera agotados. El impacto corresponde a pérdida de datos en producción.
```

**Ground-truth output:**

```json
{"etiquetas": ["dns", "memoria_alta", "timeout"], "componente": "balanceador", "severidad": "critica", "requiere_escalamiento": true, "categoria": "red"}
```

**Raw M100 greedy prediction:**

```text
repor�te L%N��rvicio�Jred�026pe�porte"}ie téendimiento caOie téendimiento caOie téendimiento caendi":mpos�éón impactorvicio�Jred�tgo caOie téendimiento caOie téendimiento caOie téo
```

## Failure 6 — `exp02-u0036`

- **Example ID:** `exp02-u0036`
- **Failure mode tag:** `truncation`
- **JSON parse ok:** False; **schema valid:** False; **truncated:** True

**Full prompt:**

```text
Extrae la clasificación estructurada del reporte. La respuesta debe ser solo un objeto JSON con categoria (red, base_de_datos, autenticacion, despliegue, rendimiento, seguridad, almacenamiento o aplicacion), severidad (baja, media, alta o critica), componente, requiere_escalamiento booleano y etiquetas como lista de cadenas.

Reporte: Ticket T-10036. Servicio afectado: gateway_edge. Entorno: producción. Área reportante: Infraestructura. Fecha del incidente: 2026-09-03. Turno: mañana. Analista asignado: María Rodríguez. El tráfico presenta fallos de enrutamiento y conexiones TCP inestables. El reporte incluye despliegue fallido y disco casi lleno. El impacto corresponde a impacto menor sin usuarios afectados.
```

**Ground-truth output:**

```json
{"categoria": "red", "severidad": "baja", "requiere_escalamiento": false, "componente": "gateway_edge", "etiquetas": ["deploy_fallido", "disco_lleno"]}
```

**Raw M100 greedy prediction:**

```text
repor�te":Q JredOiepe�porte"}ie reporterinciportra us L%N�rinci� componente Jrednsroducción c), una �Oie reporterinciportraar repor�ch�porte"} flea tiv producciónar repor�nihingq
```

## Failure 7 — `exp02-u0046`

- **Example ID:** `exp02-u0046`
- **Failure mode tag:** `truncation`
- **JSON parse ok:** False; **schema valid:** False; **truncated:** True

**Full prompt:**

```text
Responde con JSON estricto para este ticket técnico usando exactamente las claves categoria, severidad, componente, requiere_escalamiento y etiquetas. Los valores de categoria son red, base_de_datos, autenticacion, despliegue, rendimiento, seguridad, almacenamiento, aplicacion; los de severidad son baja, media, alta, critica.

Reporte: Ticket T-10046. Servicio afectado: balanceador. Entorno: staging. Área reportante: Redes. Fecha del incidente: 2026-04-15. Turno: noche. Analista asignado: María Rodríguez. El impacto corresponde a impacto medio con solución alternativa. El equipo de redes reporta problemas de resolución y conectividad degradada. Además, el monitoreo muestra consumo alto de memoria.
```

**Ground-truth output:**

```json
{"componente": "balanceador", "severidad": "media", "categoria": "red", "requiere_escalamiento": false, "etiquetas": ["memoria_alta"]}
```

**Raw M100 greedy prediction:**

```text
repor�te":mpos�éón impactorvicio�026pe�hingqticacionJ Turno autenticacion una �c afecta Etegoriafi al"],=�ticacionJred�026pe��ticacionJredtenJred�026pe�dentered�026pe�
```

## Failure 8 — `exp02-u0054`

- **Example ID:** `exp02-u0054`
- **Failure mode tag:** `truncation`
- **JSON parse ok:** False; **schema valid:** False; **truncated:** True

**Full prompt:**

```text
Clasifica el reporte técnico y responde solo con un objeto JSON válido con las claves categoria, severidad, componente, requiere_escalamiento y etiquetas. Categoria debe ser una de: red, base_de_datos, autenticacion, despliegue, rendimiento, seguridad, almacenamiento, aplicacion. Severidad debe ser una de: baja, media, alta, critica.

Reporte: Ticket T-10054. Servicio afectado: gateway_edge. Entorno: staging. Área reportante: Atención al Cliente. Fecha del incidente: 2026-03-09. Turno: tarde. Analista asignado: Laura Gómez. El impacto corresponde a molestia mínima en entorno de pruebas. Se observan cortes de conectividad y pérdida de paquetes entre nodos. El reporte incluye accesos denegados y desconexiones intermitentes.
```

**Ground-truth output:**

```json
{"requiere_escalamiento": false, "etiquetas": ["acceso_denegado", "desconexion"], "severidad": "baja", "categoria": "red", "componente": "gateway_edge"}
```

**Raw M100 greedy prediction:**

```text
repor�te L%N��rvicioTescalamiento�D e�e@�tetorno blopi Etegoriaec��te L%N��rvicio�6 Jredten p �c afecta �Oie reporterinci� componente Jrednsroducción c),
```

## Failure 9 — `exp02-u0058`

- **Example ID:** `exp02-u0058`
- **Failure mode tag:** `truncation`
- **JSON parse ok:** False; **schema valid:** False; **truncated:** True

**Full prompt:**

```text
Analiza el siguiente incidente técnico. Devuelve únicamente JSON válido, sin texto ni bloques de código, con los campos categoria, severidad, componente, requiere_escalamiento y etiquetas. Usa categoria en {red, base_de_datos, autenticacion, despliegue, rendimiento, seguridad, almacenamiento, aplicacion} y severidad en {baja, media, alta, critica}.

Reporte: Ticket T-10058. Servicio afectado: dns_service. Entorno: staging. Área reportante: Infraestructura. Fecha del incidente: 2026-04-28. Turno: noche. Analista asignado: Andrés Ramírez. Además, el monitoreo muestra datos corruptos y firma inválida del paquete. El impacto corresponde a servicio degradado con pérdida de transacciones. Se observan cortes de conectividad y pérdida de paquetes entre nodos.
```

**Ground-truth output:**

```json
{"requiere_escalamiento": true, "categoria": "red", "componente": "dns_service", "severidad": "alta", "etiquetas": ["datos_corruptos", "firma_invalida"]}
```

**Raw M100 greedy prediction:**

```text
repor�cidente�rincipal� redtumacmp�� seguridad esmientoet;�nsroducción c� red�tra��6ic correspondec afecta �c afecta �c afecta �rviciFroducción c� red�tra��602گtra��nihingq
```

## Failure 10 — `exp02-u0059`

- **Example ID:** `exp02-u0059`
- **Failure mode tag:** `truncation`
- **JSON parse ok:** False; **schema valid:** False; **truncated:** True

**Full prompt:**

```text
Responde con JSON estricto para este ticket técnico usando exactamente las claves categoria, severidad, componente, requiere_escalamiento y etiquetas. Los valores de categoria son red, base_de_datos, autenticacion, despliegue, rendimiento, seguridad, almacenamiento, aplicacion; los de severidad son baja, media, alta, critica.

Reporte: Ticket T-10059. Servicio afectado: dns_service. Entorno: producción. Área reportante: Infraestructura. Fecha del incidente: 2026-02-05. Turno: mañana. Analista asignado: Camila Torres. Se observan cortes de conectividad y pérdida de paquetes entre nodos. En los logs aparecen desconexiones intermitentes y posible fuga de datos. El impacto corresponde a degradación parcial para algunos usuarios.
```

**Ground-truth output:**

```json
{"componente": "dns_service", "severidad": "media", "requiere_escalamiento": true, "etiquetas": ["desconexion", "fuga_datos"], "categoria": "red"}
```

**Raw M100 greedy prediction:**

```text
repor�te L%N��rvicio�026 baservicio�Jred�Jred�Jred�vl;��� correspondec�ción;� baservicio�Jred�026 baservicio�vlrincipal correspondec afecta p ptgo caO
```

