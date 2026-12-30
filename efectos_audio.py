"""Post-procesamiento para radio, concierto y perifoneo."""
import numpy as np
from scipy.signal import butter, sosfilt
from pedalboard import (Pedalboard, Compressor, Gain, Reverb, Delay, Distortion,
                        HighpassFilter, LowShelfFilter, HighShelfFilter,
                        PeakFilter, Limiter)

def pasa_banda(audio, sr, bajo=400, alto=3400):
    sos = butter(4, [bajo, alto], btype="bandpass", fs=sr, output="sos")
    return sosfilt(sos, audio).astype(np.float32)

def aplicar_efectos(audio, sr, emocion, intensidad):
    """La fuerza del efecto crece con la intensidad.
    El filtro, eco, reverb y compresión de Perifoneo se aplican siempre."""
    t = intensidad / 100
    audio = np.asarray(audio, dtype=np.float32)
    # Silencio al final para que no se corten el eco ni la reverberación
    if emocion in ("Locutor tipo Concierto", "Perifoneo"):
        audio = np.concatenate([audio, np.zeros(int(sr * 0.8), np.float32)])

    cadena = []
    if emocion == "Locutor de Radio":
        cadena = [HighpassFilter(70), LowShelfFilter(150, gain_db=4 * t),
                  HighShelfFilter(5000, gain_db=5 * t),
                  Compressor(threshold_db=-12 - 8 * t, ratio=1 + 3 * t)]
    elif emocion == "Locutor tipo Concierto":
        cadena = [Compressor(threshold_db=-18, ratio=1 + 3 * t),
                  Delay(delay_seconds=0.22, feedback=0.2, mix=0.18 * t),
                  Reverb(room_size=0.85, wet_level=0.30 * t, dry_level=0.8)]
    elif emocion == "Fuerte":
        cadena = [Gain(6 * t), Compressor(threshold_db=-12 - 12 * t, ratio=1 + 7 * t)]
    elif emocion == "Agresivo":
        cadena = [Distortion(drive_db=10 * t), Gain(-4 * t),
                  PeakFilter(2800, gain_db=6 * t, q=1.0),
                  Compressor(threshold_db=-16, ratio=1 + 4 * t)]
    elif emocion == "Calmado":
        cadena = [HighShelfFilter(6000, gain_db=-4 * t),
                  LowShelfFilter(200, gain_db=2 * t)]
    elif emocion == "Perifoneo":
        audio = pasa_banda(audio, sr)
        cadena = [Delay(delay_seconds=0.08, feedback=0.25, mix=0.25),
                  Reverb(room_size=0.25, wet_level=0.15, dry_level=0.85),
                  Gain(6 + 4 * t),
                  Compressor(threshold_db=-20, ratio=6, attack_ms=2, release_ms=80)]

    if cadena:
        audio = Pedalboard(cadena + [Limiter(threshold_db=-1)])(audio, sr)
    pico = np.max(np.abs(audio))
    return audio * (0.89 / pico) if pico > 0 else audio  # normaliza a -1 dB
