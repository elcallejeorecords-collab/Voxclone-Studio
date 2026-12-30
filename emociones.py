"""Emociones: la intensidad (0-100) mezcla la voz Normal con la emoción elegida."""

#                      estabilidad, estilo, velocidad
EMOCIONES = {
    "Normal":               (75, 20, 1.00),
    "Locutor de Radio":     (60, 65, 1.05),
    "Locutor tipo Concierto": (45, 90, 1.10),
    "Fuerte":               (55, 75, 1.02),
    "Agresivo":             (35, 95, 1.15),
    "Calmado":              (85, 25, 0.90),
    "Perifoneo":            (50, 80, 1.05),
}

def aplicar_emocion(emocion, intensidad):
    """Devuelve estabilidad, estilo y velocidad interpolados desde Normal."""
    t = max(0, min(100, intensidad)) / 100
    base, meta = EMOCIONES["Normal"], EMOCIONES[emocion]
    est, esti, vel = (b + (m - b) * t for b, m in zip(base, meta))
    return round(est), round(esti), round(vel, 2)

def parametros_xtts(estabilidad, similitud, estilo, velocidad):
    """Traduce los controles a parámetros de XTTS v2.
    Menos estabilidad = más temperatura = más expresividad."""
    inest, esti, sim = 1 - estabilidad / 100, estilo / 100, similitud / 100
    return {
        "temperature": round(0.45 + 0.40 * inest + 0.10 * esti, 2),
        "top_p": round(0.75 + 0.15 * inest + 0.05 * esti, 2),
        "top_k": int(30 + 40 * inest + 10 * esti),
        "repetition_penalty": round(3.0 + 4.0 * estabilidad / 100, 1),
        "speed": float(velocidad),
        "gpt_cond_len": int(6 + 24 * sim),  # segundos de referencia usados
    }
