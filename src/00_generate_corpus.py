#!/usr/bin/env python3
"""Deterministic generator for the EXP-02 Spanish structured-JSON corpus and canary set.

Provenance: fully synthetic, generated locally with Python stdlib (seed 42); no
third-party text is copied. Output is released under CC0-1.0 (public domain
dedication). The raw corpus deliberately contains exact and near duplicates so
that 01_prepare_splits.py exercises both deduplication stages.

Task: multiclass/multilabel technical incident triage in Spanish. The assistant
must answer with a strict JSON object:
  {"categoria": ..., "severidad": ..., "componente": ...,
   "requiere_escalamiento": bool, "etiquetas": [...]}
Key order is permuted per row to keep Gate 1 (top-3-word assistant prefix
repetition) far below 10%. Ten percent of the 2,000 unique rows receive
controlled label corruption (baked into raw data; validation is drawn from
clean rows only, see 01_prepare_splits.py).
"""
from __future__ import annotations

import argparse
import json
import random
from collections import OrderedDict
from pathlib import Path

SEED = 42
ROWS_PER_CATEGORY = 250
NOISY_PER_CATEGORY = 25  # 8 * 25 = 200 / 2000 = 10.0% of deduplicated corpus
EXACT_DUPLICATES = 400
NEAR_DUPLICATES = 200

CATEGORIES = [
    "red",
    "base_de_datos",
    "autenticacion",
    "despliegue",
    "rendimiento",
    "seguridad",
    "almacenamiento",
    "aplicacion",
]

SEVERITIES = ["baja", "media", "alta", "critica"]

COMPONENTS = {
    "red": ["gateway_edge", "balanceador", "dns_service", "vpn_acceso"],
    "base_de_datos": ["db_principal", "replica_lectura", "db_analitica"],
    "autenticacion": ["servicio_auth", "sso_portal", "token_service"],
    "despliegue": ["pipeline_ci", "orquestador_deploy", "registro_imagenes"],
    "rendimiento": ["api_catalogo", "worker_batch", "cache_redis", "api_pagos"],
    "seguridad": ["waf_perimetro", "gestor_secretos", "api_pagos", "portal_web"],
    "almacenamiento": ["almacen_blob", "volumen_datos", "cola_eventos"],
    "aplicacion": ["portal_web", "api_pagos", "app_movil", "api_catalogo"],
}
ALL_COMPONENTS = sorted({c for v in COMPONENTS.values() for c in v})

TAG_CUES = {
    "error_500": "errores HTTP 500",
    "latencia": "latencia elevada",
    "timeout": "tiempos de espera agotados",
    "desconexion": "desconexiones intermitentes",
    "datos_corruptos": "datos corruptos",
    "acceso_denegado": "accesos denegados",
    "cpu_alta": "uso de CPU al máximo",
    "memoria_alta": "consumo alto de memoria",
    "disco_lleno": "disco casi lleno",
    "deploy_fallido": "despliegue fallido",
    "certificado_expirado": "certificado expirado",
    "dns": "fallos de DNS",
    "replica_retrasada": "réplica retrasada",
    "fuga_datos": "posible fuga de datos",
    "phishing": "correo sospechoso de phishing",
    "firma_invalida": "firma inválida del paquete",
}
TAGS = sorted(TAG_CUES)

ESCALATE_TAGS = {"fuga_datos", "phishing", "datos_corruptos"}

CATEGORY_CUES = {
    "red": [
        "Se observan cortes de conectividad y pérdida de paquetes entre nodos.",
        "El tráfico presenta fallos de enrutamiento y conexiones TCP inestables.",
        "El equipo de redes reporta problemas de resolución y conectividad degradada.",
        "Las conexiones TCP se reinician por saturación del enlace principal.",
    ],
    "base_de_datos": [
        "Se detectan consultas SQL lentas con bloqueos de tabla y deadlocks frecuentes.",
        "El motor relacional registra bloqueos prolongados y planes de ejecución degradados.",
        "La base de datos muestra transacciones atascadas y contención de escrituras.",
        "El motor SQL presenta deadlocks repetidos y consultas bloqueadas.",
    ],
    "autenticacion": [
        "Los usuarios reportan inicios de sesión fallidos y credenciales rechazadas.",
        "El flujo OAuth devuelve sesiones inválidas tras validar credenciales.",
        "El servicio de identidad no valida sesiones y expulsa cuentas activas.",
        "Los intentos de inicio de sesión fallan por tokens no autorizados.",
    ],
    "despliegue": [
        "El pipeline de CI/CD falla durante la compilación y publicación.",
        "La nueva versión no arranca tras el release en el clúster.",
        "El orquestador reporta pods en CrashLoopBackOff después del release.",
        "La integración continua bloquea el artefacto por una imagen defectuosa.",
    ],
    "rendimiento": [
        "El sistema presenta respuestas lentas y saturación de hilos.",
        "Los tiempos de respuesta crecen por procesamiento pesado en la aplicación.",
        "La aplicación está lenta por contención de hilos y colas saturadas.",
        "Los usuarios reportan lentitud generalizada durante picos de carga.",
    ],
    "seguridad": [
        "Se detectan intentos de intrusión y accesos no autorizados.",
        "El WAF registra intentos de intrusión contra el perímetro.",
        "Credenciales comprometidas de un empleado fueron usadas en accesos no autorizados.",
        "El escaneo de seguridad encuentra secretos expuestos en el repositorio.",
    ],
    "almacenamiento": [
        "El volumen de disco muestra espacio insuficiente en el volumen principal.",
        "El almacenamiento de objetos devuelve errores por cuota agotada.",
        "El sistema de archivos reporta bloques dañados y errores de lectura.",
        "El servicio de almacenamiento presenta cuota agotada y problemas de escritura.",
    ],
    "aplicacion": [
        "La aplicación registra excepciones no controladas al procesar solicitudes.",
        "El portal muestra respuestas incorrectas y fallos internos.",
        "Los formularios no guardan cambios por un fallo interno de validación.",
        "La lógica de negocio devuelve resultados inconsistentes en producción.",
    ],
}

SEVERITY_PHRASES = {
    "baja": [
        "impacto menor sin usuarios afectados",
        "molestia mínima en entorno de pruebas",
        "afectación leve y tolerable",
        "solo afecta a un usuario interno",
    ],
    "media": [
        "degradación parcial para algunos usuarios",
        "afectación moderada en horario laboral",
        "lentitud perceptible pero operativa",
        "impacto medio con solución alternativa",
    ],
    "alta": [
        "caída parcial del servicio en producción",
        "afectación grave a varios equipos",
        "servicio degradado con pérdida de transacciones",
        "incidente alto que afecta clientes activos",
    ],
    "critica": [
        "caída total del servicio crítico",
        "indisponibilidad general de la plataforma",
        "pérdida de datos en producción",
        "incidente crítico con clientes bloqueados",
    ],
}

INSTRUCTIONS = [
    (
        "Clasifica el reporte técnico y responde solo con un objeto JSON válido con las claves "
        "categoria, severidad, componente, requiere_escalamiento y etiquetas. Categoria debe ser "
        "una de: red, base_de_datos, autenticacion, despliegue, rendimiento, seguridad, "
        "almacenamiento, aplicacion. Severidad debe ser una de: baja, media, alta, critica."
    ),
    (
        "Analiza el siguiente incidente técnico. Devuelve únicamente JSON válido, sin texto ni "
        "bloques de código, con los campos categoria, severidad, componente, "
        "requiere_escalamiento y etiquetas. Usa categoria en {red, base_de_datos, autenticacion, "
        "despliegue, rendimiento, seguridad, almacenamiento, aplicacion} y severidad en "
        "{baja, media, alta, critica}."
    ),
    (
        "Extrae la clasificación estructurada del reporte. La respuesta debe ser solo un objeto "
        "JSON con categoria (red, base_de_datos, autenticacion, despliegue, rendimiento, "
        "seguridad, almacenamiento o aplicacion), severidad (baja, media, alta o critica), "
        "componente, requiere_escalamiento booleano y etiquetas como lista de cadenas."
    ),
    (
        "Responde con JSON estricto para este ticket técnico usando exactamente las claves "
        "categoria, severidad, componente, requiere_escalamiento y etiquetas. Los valores de "
        "categoria son red, base_de_datos, autenticacion, despliegue, rendimiento, seguridad, "
        "almacenamiento, aplicacion; los de severidad son baja, media, alta, critica."
    ),
]

ENVS = ["producción", "staging", "preproducción", "cloud-principal"]
AREAS = [
    "Operaciones",
    "Soporte Nivel 2",
    "Infraestructura",
    "Desarrollo",
    "Seguridad TI",
    "Calidad",
    "Plataforma",
    "Redes",
    "DBA",
    "Atención al Cliente",
]
SHIFTS = ["mañana", "tarde", "noche"]
ANALYSTS = [
    "Laura Gómez",
    "Carlos Pérez",
    "María Rodríguez",
    "Diego Fernández",
    "Sofía Martínez",
    "Javier López",
    "Camila Torres",
    "Andrés Ramírez",
]
DEPLOY_FALLIDO_PHRASES = [
    "Se registran {cue}.",
    "En los logs aparecen {cue}.",
    "Además, el monitoreo muestra {cue}.",
    "El reporte incluye {cue}.",
]
TICKET_NUMBER_BASE = 10000


def build_instruction(rng: random.Random) -> str:
    return rng.choice(INSTRUCTIONS)


def join_tag_cues(tags: list[str]) -> str:
    cues = [TAG_CUES[t] for t in tags]
    if len(cues) == 1:
        return cues[0]
    if len(cues) == 2:
        return f"{cues[0]} y {cues[1]}"
    return f"{cues[0]}, {cues[1]} y {cues[2]}"


def strip_accents_lower(text: str) -> str:
    import unicodedata

    norm = unicodedata.normalize("NFKD", text.lower())
    return "".join(ch for ch in norm if not unicodedata.combining(ch))


def escalate_for(severity: str, tags: list[str]) -> bool:
    return severity in {"alta", "critica"} or bool(set(tags) & ESCALATE_TAGS)


def serialise_output(values: dict, key_order: list[str]) -> str:
    ordered = OrderedDict((k, values[k]) for k in key_order)
    return json.dumps(ordered, ensure_ascii=False)


def mutate_label(rng: random.Random, values: dict, noise_type: str) -> dict:
    out = dict(values)
    if noise_type == "categoria":
        options = [c for c in CATEGORIES if c != out["categoria"]]
        out["categoria"] = rng.choice(options)
    elif noise_type == "severidad":
        options = [s for s in SEVERITIES if s != out["severidad"]]
        out["severidad"] = rng.choice(options)
    elif noise_type == "componente":
        options = [c for c in ALL_COMPONENTS if c != out["componente"]]
        out["componente"] = rng.choice(options)
    elif noise_type == "etiquetas":
        tags = list(out["etiquetas"])
        options = [t for t in TAGS if t not in tags]
        replacement = rng.choice(options)
        if len(tags) >= 2:
            idx = rng.randrange(len(tags))
            tags[idx] = replacement
        else:
            tags.append(replacement)
        out["etiquetas"] = sorted(set(tags))
    elif noise_type == "escalamiento":
        out["requiere_escalamiento"] = not bool(out["requiere_escalamiento"])
    else:
        raise ValueError(noise_type)
    return out


def make_corpus_rng(seed: int = SEED) -> tuple[list[dict], list[dict]]:
    rng = random.Random(seed)
    noise_types = ["categoria", "severidad", "componente", "etiquetas", "escalamiento"]
    unique_rows: list[dict] = []
    counter = 0

    for category in CATEGORIES:
        for _ in range(ROWS_PER_CATEGORY):
            counter += 1
            severity = rng.choice(SEVERITIES)
            component = rng.choice(COMPONENTS[category])
            n_tags = rng.choice([1, 2, 2, 3, 3])
            tags = sorted(rng.sample(TAGS, n_tags))
            values = {
                "categoria": category,
                "severidad": severity,
                "componente": component,
                "requiere_escalamiento": escalate_for(severity, tags),
                "etiquetas": tags,
            }

            ticket = f"T-{TICKET_NUMBER_BASE + counter}"
            env = rng.choice(ENVS)
            area = rng.choice(AREAS)
            shift = rng.choice(SHIFTS)
            analyst = rng.choice(ANALYSTS)
            month = rng.randint(1, 12)
            day = rng.randint(1, 28)
            date = f"2026-{month:02d}-{day:02d}"

            cat_cue = rng.choice(CATEGORY_CUES[category])
            impact = rng.choice(SEVERITY_PHRASES[severity])
            tag_sentence = rng.choice(DEPLOY_FALLIDO_PHRASES).format(
                cue=join_tag_cues(tags)
            )
            incident_sentences = [
                cat_cue,
                f"El impacto corresponde a {impact}.",
                tag_sentence,
            ]
            rng.shuffle(incident_sentences)
            context_sentence = (
                f"Ticket {ticket}. Servicio afectado: {component}. Entorno: {env}. "
                f"Área reportante: {area}. Fecha del incidente: {date}. Turno: {shift}. "
                f"Analista asignado: {analyst}."
            )
            report = context_sentence + " " + " ".join(incident_sentences)
            instruction = build_instruction(rng)
            prompt = f"{instruction}\n\nReporte: {report}"

            key_order = rng.sample(
                [
                    "categoria",
                    "severidad",
                    "componente",
                    "requiere_escalamiento",
                    "etiquetas",
                ],
                k=5,
            )
            unique_rows.append(
                {
                    "id": f"exp02-u{counter:04d}",
                    "prompt": prompt,
                    "output": serialise_output(values, key_order),
                    "meta": {
                        "stratum": category,
                        "noise_injected": False,
                        "noise_type": None,
                        "source": "synthetic_exp02_v1",
                        "generator_seed": seed,
                    },
                }
            )

    # Controlled label noise: exactly 25 rows per category (200/2000 = 10.0%).
    by_category: dict[str, list[dict]] = {c: [] for c in CATEGORIES}
    for row in unique_rows:
        by_category[row["meta"]["stratum"]].append(row)
    for category in CATEGORIES:
        selected = rng.sample(by_category[category], NOISY_PER_CATEGORY)
        for i, row in enumerate(selected):
            values = json.loads(row["output"])
            noise_type = noise_types[i % len(noise_types)]
            mutated = mutate_label(rng, values, noise_type)
            # Preserve the row's original JSON key order.
            key_order = list(values.keys())
            row["output"] = serialise_output(mutated, key_order)
            row["meta"]["noise_injected"] = True
            row["meta"]["noise_type"] = noise_type

    # Shuffle unique rows deterministically; duplicates are appended afterwards
    # so exact/near dedup deterministically retains the canonical rows.
    rng.shuffle(unique_rows)

    exact_rows: list[dict] = []
    for i in range(EXACT_DUPLICATES):
        src = rng.choice(unique_rows)
        copy = json.loads(json.dumps(src, ensure_ascii=False))
        copy["id"] = f"exp02-dup{i + 1:04d}"
        copy["meta"]["duplicate_of"] = src["id"]
        copy["meta"]["duplicate_kind"] = "exact"
        exact_rows.append(copy)

    near_rows: list[dict] = []
    near_sources = rng.sample(unique_rows, NEAR_DUPLICATES)
    near_counter = 0
    for src in near_sources:
        near_counter += 1
        copy = json.loads(json.dumps(src, ensure_ascii=False))
        # Single-token perturbation of the ticket number; output and all labels
        # stay identical so 5-word-shingle Jaccard remains well above 0.85.
        old_ticket = src["prompt"].split("Ticket ", 1)[1].split(".", 1)[0]
        new_ticket = f"T-8{near_counter:04d}"
        prompt = src["prompt"].replace(f"Ticket {old_ticket}.", f"Ticket {new_ticket}.")
        copy["id"] = f"exp02-near{near_counter:04d}"
        copy["prompt"] = prompt
        copy["meta"]["duplicate_of"] = src["id"]
        copy["meta"]["duplicate_kind"] = "near"
        near_rows.append(copy)

    raw_rows = unique_rows + exact_rows + near_rows
    return raw_rows, unique_rows


def make_canary_rows() -> list[dict]:
    rows: list[dict] = []

    def add(category: str, prompt: str, expected, scoring: dict):
        rows.append(
            {
                "id": f"canary-{len(rows) + 1:02d}",
                "category": category,
                "prompt": prompt,
                "expected": expected,
                "scoring": scoring,
            }
        )

    exact = lambda value: {"type": "exact_normalized", "expected": value}
    # 15 reasoning
    add("razonamiento", "Si Ana es mayor que Luis y Luis es mayor que Pedro, ¿quién es el menor? Responde solo con el nombre.", "Pedro", exact("Pedro"))
    add("razonamiento", "Un tren recorre 120 km en 2 horas. ¿Cuál es su velocidad en km/h? Responde solo con el número.", "60", exact("60"))
    add("razonamiento", "¿Cuántos lados tiene un hexágono? Responde solo con el número.", "6", exact("6"))
    add("razonamiento", "Si hoy es martes, ¿qué día será dentro de 3 días? Responde solo con el nombre del día.", "viernes", exact("viernes"))
    add("razonamiento", "Completa la serie: 2, 4, 8, 16, ___. Responde solo con el número.", "32", exact("32"))
    add("razonamiento", "María tiene 3 manzanas y compra 5 más. ¿Cuántas manzanas tiene? Responde solo con el número.", "8", exact("8"))
    add("razonamiento", "Si todos los gatos son mamíferos y Michi es un gato, ¿Michi es mamífero? Responde solo con sí o no.", "sí", exact("sí"))
    add("razonamiento", "Un reloj marca las 3:00. ¿Qué ángulo forman las agujas en grados? Responde solo con el número.", "90", exact("90"))
    add("razonamiento", "Si 5 obreros construyen una pared en 10 días, ¿cuántos días tardan 10 obreros al mismo ritmo? Responde solo con el número.", "5", exact("5"))
    add("razonamiento", "¿Cuál es el siguiente número primo después de 7? Responde solo con el número.", "11", exact("11"))
    add("razonamiento", "El agua hierve a 100 °C al nivel del mar. Si la presión aumenta, ¿la temperatura de ebullición sube o baja? Responde solo con sube o baja.", "sube", exact("sube"))
    add("razonamiento", "En una fila de 4 personas, Juan está delante de Sara y detrás de Pedro. ¿Quién está primero? Responde solo con el nombre.", "Pedro", exact("Pedro"))
    add("razonamiento", "¿Cuántos minutos hay en una hora y media? Responde solo con el número.", "90", exact("90"))
    add("razonamiento", "Si un cuadrado tiene lado 4 cm, ¿cuál es su área en cm²? Responde solo con el número.", "16", exact("16"))
    add("razonamiento", "Si llueve, el suelo se moja. El suelo está mojado. ¿Podemos asegurar que llovió? Responde solo con sí o no.", "no", exact("no"))

    # 15 instruction following
    add("seguimiento_instrucciones", "Responde únicamente con la palabra HOLA en mayúsculas.", "HOLA", exact("HOLA"))
    add("seguimiento_instrucciones", "Responde solo con el número 42.", "42", exact("42"))
    add("seguimiento_instrucciones", "Escribe la palabra 'gato' tres veces separadas por un espacio.", "gato gato gato", exact("gato gato gato"))
    add("seguimiento_instrucciones", "Responde con sí o no: ¿2 + 2 es 4?", "sí", exact("sí"))
    add("seguimiento_instrucciones", "Empieza tu respuesta con 'Listo:' y luego escribe la palabra ok.", "Listo: ok", exact("Listo: ok"))
    add("seguimiento_instrucciones", "Devuelve solo este JSON: {\"ok\": true}", {"ok": True}, {"type": "json_equals", "expected": {"ok": True}})
    add("seguimiento_instrucciones", "Nombra tres frutas separadas por comas, sin texto adicional.", "(3 frutas separadas por comas)", {"type": "comma_items", "count": 3})
    add("seguimiento_instrucciones", "Responde con una sola palabra: la capital de Francia.", "París", exact("París"))
    add("seguimiento_instrucciones", "Traduce 'hello' al español en una sola palabra.", "hola", exact("hola"))
    add("seguimiento_instrucciones", "Escribe exactamente cinco palabras separadas por espacios.", "(5 palabras cualesquiera)", {"type": "word_count", "count": 5})
    add("seguimiento_instrucciones", "Responde en orden inverso las letras de 'abc' sin espacios.", "cba", exact("cba"))
    add("seguimiento_instrucciones", "Devuelve una lista JSON de dos números: [1, 2].", [1, 2], {"type": "json_equals", "expected": [1, 2]})
    add("seguimiento_instrucciones", "Responde solo con la palabra 'rojo' en inglés.", "red", exact("red"))
    add("seguimiento_instrucciones", "Responde solo con la palabra 'tres' repetida dos veces separadas por un guion.", "tres-tres", exact("tres-tres"))
    add("seguimiento_instrucciones", "Devuelve solo el valor booleano true en JSON.", True, {"type": "json_equals", "expected": True})

    # 10 common-sense / negation
    add("sentido_comun_negacion", "¿Un pingüino puede volar? Responde solo con sí o no.", "no", exact("no"))
    add("sentido_comun_negacion", "Si está lloviendo, ¿necesito paraguas? Responde solo con sí o no.", "sí", exact("sí"))
    add("sentido_comun_negacion", "¿El fuego es frío? Responde solo con sí o no.", "no", exact("no"))
    add("sentido_comun_negacion", "Nadie puede salir. Ana quiere salir. ¿Puede Ana salir? Responde solo con sí o no.", "no", exact("no"))
    add("sentido_comun_negacion", "No todos los pájaros vuelan. ¿Es cierto que ningún pájaro vuela? Responde solo con sí o no.", "no", exact("no"))
    add("sentido_comun_negacion", "¿Cuántas patas tiene una araña? Responde solo con el número.", "8", exact("8"))
    add("sentido_comun_negacion", "¿Es más pesado un elefante que una pluma? Responde solo con sí o no.", "sí", exact("sí"))
    add("sentido_comun_negacion", "Si una regla dice 'no tocar', ¿está permitido tocar? Responde solo con sí o no.", "no", exact("no"))
    add("sentido_comun_negacion", "¿El hielo está caliente? Responde solo con sí o no.", "no", exact("no"))
    add("sentido_comun_negacion", "Un semáforo en rojo indica 'detente'. ¿Debes avanzar? Responde solo con sí o no.", "no", exact("no"))

    assert len(rows) == 40, len(rows)
    return rows


def schema() -> dict:
    return {
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "title": "EXP-02 incident triage output",
        "type": "object",
        "additionalProperties": False,
        "required": [
            "categoria",
            "severidad",
            "componente",
            "requiere_escalamiento",
            "etiquetas",
        ],
        "properties": {
            "categoria": {"type": "string", "enum": CATEGORIES},
            "severidad": {"type": "string", "enum": SEVERITIES},
            "componente": {"type": "string", "enum": ALL_COMPONENTS},
            "requiere_escalamiento": {"type": "boolean"},
            "etiquetas": {
                "type": "array",
                "minItems": 1,
                "maxItems": 3,
                "uniqueItems": True,
                "items": {"type": "string", "enum": TAGS},
            },
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data-dir",
        default=str(Path(__file__).resolve().parent.parent / "data"),
        help="Destination data directory (default: <workspace>/data)",
    )
    args = parser.parse_args()
    data_dir = Path(args.data_dir)
    raw_dir = data_dir / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)

    raw_rows, unique_rows = make_corpus_rng(SEED)
    canary_rows = make_canary_rows()

    with (raw_dir / "corpus.jsonl").open("w", encoding="utf-8") as f:
        for row in raw_rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    with (raw_dir / "canary_set.jsonl").open("w", encoding="utf-8") as f:
        for row in canary_rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    with (data_dir / "schema.json").open("w", encoding="utf-8") as f:
        json.dump(schema(), f, ensure_ascii=False, indent=2)
        f.write("\n")

    noisy_unique = sum(1 for r in unique_rows if r["meta"]["noise_injected"])
    print(
        json.dumps(
            {
                "raw_rows": len(raw_rows),
                "unique_rows": len(unique_rows),
                "exact_duplicates": EXACT_DUPLICATES,
                "near_duplicates": NEAR_DUPLICATES,
                "noisy_unique": noisy_unique,
                "noise_fraction_unique": noisy_unique / len(unique_rows),
                "canary_rows": len(canary_rows),
                "corpus_path": str(raw_dir / "corpus.jsonl"),
                "canary_path": str(raw_dir / "canary_set.jsonl"),
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
