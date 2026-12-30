"""VoxClone Studio: clonación de voz local en español con XTTS v2."""
import json, os, re, shutil, sys, tempfile, textwrap, uuid
from pathlib import Path

print("Iniciando VoxClone, puede tardar varios minutos...", flush=True)
print("1/4 Cargando librerías", flush=True)
import gradio as gr
import numpy as np
import soundfile as sf
import torch
from TTS.api import TTS

from emociones import EMOCIONES, aplicar_emocion, parametros_xtts
from efectos_audio import aplicar_efectos

# En el .exe, las voces y FFmpeg están junto al ejecutable
RAIZ = Path(sys.executable if getattr(sys, "frozen", False) else __file__).parent
os.environ["PATH"] = str(RAIZ) + os.pathsep + os.environ["PATH"]
VOCES = RAIZ / "voces_guardadas"
VOCES.mkdir(exist_ok=True)
from pydub import AudioSegment
SALIDAS = Path(tempfile.mkdtemp())
SR = 24000  # frecuencia de salida de XTTS v2
MODELO = None

def cargar_modelo():
    """Carga XTTS una sola vez (la primera vez lo descarga, unos 2 GB)."""
    global MODELO
    if MODELO is None:
        dispositivo = "cuda" if torch.cuda.is_available() else "cpu"
        print("2/4 Preparando el modelo (la primera vez descarga unos 2 GB)", flush=True)
        api = TTS("tts_models/multilingual/multi-dataset/xtts_v2").to(dispositivo)
        MODELO = api.synthesizer.tts_model
    return MODELO

# ---------- Texto ----------
def analizar_texto(texto):
    """Separa en frases y asigna una pausa según el signo. Admite [pausa]."""
    for viejo, nuevo in {"Cra.": "carrera", "Cl.": "calle", "Dr.": "doctor",
                         "#": " número ", "&": " y "}.items():
        texto = texto.replace(viejo, nuevo)
    partes = []
    for frase in re.findall(r"\[pausa\]|[^.!?…\n\[]+(?:\.(?=\d)[^.!?…\n\[]+)*[.!?…]*",
                            texto, flags=re.I):
        frase = frase.strip()
        if frase.lower() == "[pausa]":
            partes.append(("", 0.8))
            continue
        if not re.search(r"\w", frase):
            continue
        pausa = 0.7 if frase.endswith(("...", "…")) else 0.35
        if frase.endswith(".") and not frase.endswith("..."):
            frase = frase[:-1]  # evita que el modelo pronuncie "punto"
        trozos = textwrap.wrap(frase, 220)  # XTTS admite frases cortas
        partes += [(x, 0.1) for x in trozos[:-1]] + [(trozos[-1], pausa)]
    return partes

# ---------- Voz ----------
def preparar_referencia(ruta):
    """Convierte cualquier formato a WAV mono y devuelve ruta y duración."""
    audio = AudioSegment.from_file(ruta).set_channels(1).set_frame_rate(22050)
    destino = SALIDAS / f"ref_{uuid.uuid4().hex}.wav"
    audio.export(destino, format="wav")
    return destino, len(audio) / 1000

def revisar_audio(ruta):
    if not ruta:
        return ""
    _, segundos = preparar_referencia(ruta)
    if segundos < 10:
        return f"⚠️ El audio dura {segundos:.1f} s. Se recomiendan al menos 10 s."
    return f"✅ Audio de {segundos:.1f} s."

def generar(ruta, texto, consiente, emocion, intensidad,
            estabilidad, similitud, estilo, velocidad, progreso=gr.Progress()):
    if not consiente:
        raise gr.Error("Marca la casilla de consentimiento.")
    if not ruta:
        raise gr.Error("Sube primero un audio de tu voz.")
    partes = analizar_texto((texto or "")[:500])
    if not any(frase for frase, _ in partes):
        raise gr.Error("Escribe el texto de la cuña.")
    referencia, _ = preparar_referencia(ruta)
    p = parametros_xtts(estabilidad, similitud, estilo, velocidad)
    largo = p.pop("gpt_cond_len")

    progreso(0.1, desc="Analizando tu voz")
    modelo = cargar_modelo()
    # Huella de voz: latentes de estilo + embedding del hablante
    latente, huella = modelo.get_conditioning_latents(
        audio_path=[str(referencia)], gpt_cond_len=largo,
        gpt_cond_chunk_len=4, max_ref_length=30)

    audios = []
    for i, (frase, pausa) in enumerate(partes):
        progreso(0.2 + 0.7 * i / len(partes), desc="Generando audio")
        if frase:
            salida = modelo.inference(frase, "es", latente, huella,
                                      enable_text_splitting=False, **p)
            audios.append(np.asarray(salida["wav"], dtype=np.float32))
        audios.append(np.zeros(int(SR * pausa), np.float32))

    final = aplicar_efectos(np.concatenate(audios), SR, emocion, intensidad)
    base = SALIDAS / f"cuna_{uuid.uuid4().hex[:8]}"
    wav, mp3 = f"{base}.wav", f"{base}.mp3"
    sf.write(wav, final, SR, subtype="PCM_16")
    AudioSegment.from_wav(wav).export(mp3, format="mp3", bitrate="192k")
    return wav, gr.update(value=wav), gr.update(value=mp3)

# ---------- Voces guardadas ----------
def listar():
    return sorted(d.name for d in VOCES.iterdir() if (d / "config.json").exists())

def guardar(nombre, ruta, transcripcion, consiente, emocion, intensidad):
    nombre = re.sub(r"[^\w \-]", "", nombre or "").strip()
    if not (nombre and ruta and consiente):
        raise gr.Error("Faltan el nombre, el audio o el consentimiento.")
    referencia, segundos = preparar_referencia(ruta)
    carpeta = VOCES / nombre
    carpeta.mkdir(exist_ok=True)
    shutil.copy(referencia, carpeta / "referencia.wav")
    (carpeta / "transcripcion.txt").write_text(transcripcion or "", encoding="utf-8")
    config = {"nombre": nombre, "duracion": segundos, "idioma": "es",
              "emocion": emocion, "intensidad": intensidad}
    (carpeta / "config.json").write_text(
        json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8")
    gr.Info(f"Voz «{nombre}» guardada.")
    return gr.update(choices=listar(), value=nombre)

def cargar(nombre):
    if not nombre:
        raise gr.Error("Elige una voz de la lista.")
    c = VOCES / nombre
    cfg = json.loads((c / "config.json").read_text(encoding="utf-8"))
    return (str(c / "referencia.wav"),
            (c / "transcripcion.txt").read_text(encoding="utf-8"),
            nombre, cfg["emocion"], cfg["intensidad"], False)

def borrar(nombre, seguro):
    if not (nombre in listar() and seguro):
        raise gr.Error("Elige una voz y marca «Confirmar borrado».")
    shutil.rmtree(VOCES / nombre)
    return gr.update(choices=listar(), value=None), False

# ---------- Interfaz ----------
CSS = """
.gradio-container{max-width:1400px!important;background:#171b1f!important}
#cabecera{border-bottom:3px solid #e8ff3c;padding:8px 0}
#cabecera h1{color:#e8ff3c;margin:0}
.panel{background:#222830;border:1px solid #39424c;border-radius:10px;padding:14px}
#generar{background:#e8ff3c;color:#14171a;font-size:1.3rem;font-weight:800}
#resultado{border:2px solid #3fe0f5}
"""

with gr.Blocks(title="VoxClone Studio", css=CSS,
               js="()=>document.body.classList.add('dark')",
               theme=gr.themes.Base(primary_hue="cyan", neutral_hue="slate")) as app:
    gr.Markdown("# 🎙️ VoxClone Studio\nCuñas radiales y perifoneo con tu propia voz",
                elem_id="cabecera")
    with gr.Tab("Clonar y Probar Voz"):
        with gr.Row():
            with gr.Column(elem_classes="panel", min_width=300):
                gr.Markdown("### Tu voz")
                audio = gr.Audio(label="Audio de referencia (.wav .mp3 .m4a .ogg)",
                                 sources=["upload"], type="filepath")
                aviso = gr.Markdown()
                transcripcion = gr.Textbox(
                    label="Escribe exactamente lo que dice el audio que subiste", lines=3)
                consiente = gr.Checkbox(
                    label="Confirmo que esta es mi voz o tengo consentimiento para clonarla")
                gr.Markdown("### Guardar voz")
                nombre = gr.Textbox(label="Nombre de la voz", placeholder="Mi Voz Radio")
                b_guardar = gr.Button("GUARDAR VOZ")
                lista = gr.Dropdown(listar(), value=None, label="Voces guardadas")
                b_cargar = gr.Button("Cargar voz")
                seguro = gr.Checkbox(label="Confirmar borrado")
                b_borrar = gr.Button("Borrar voz", variant="stop")
            with gr.Column(scale=2, elem_classes="panel", min_width=360):
                gr.Markdown("### Estudio de locución")
                texto = gr.Textbox(label="Texto de prueba / texto de la cuña",
                                   lines=8, max_length=500,
                                   placeholder="¡Atención! [pausa] Llegó el gran remate...")
                b_generar = gr.Button("GENERAR CLONACIÓN", elem_id="generar")
                resultado = gr.Audio(label="Audio generado", type="filepath",
                                     elem_id="resultado", interactive=False)
                with gr.Row():
                    d_wav = gr.DownloadButton("Descargar WAV")
                    d_mp3 = gr.DownloadButton("Descargar MP3")
            with gr.Column(elem_classes="panel", min_width=300):
                gr.Markdown("### Carácter y emoción")
                emocion = gr.Radio(list(EMOCIONES), value="Locutor de Radio", label="Carácter")
                intensidad = gr.Slider(0, 100, 70, step=1, label="Intensidad (%)")
                est0, esti0, vel0 = aplicar_emocion("Locutor de Radio", 70)
                velocidad = gr.Slider(0.5, 1.5, vel0, step=0.01, label="Velocidad")
                with gr.Accordion("Controles avanzados", open=False):
                    estabilidad = gr.Slider(0, 100, est0, step=1, label="Estabilidad")
                    similitud = gr.Slider(0, 100, 75, step=1, label="Similitud")
                    estilo = gr.Slider(0, 100, esti0, step=1, label="Exageración de estilo")

    audio.change(revisar_audio, audio, aviso)
    # Al cambiar emoción o intensidad, los controles se ajustan solos
    for control in (emocion, intensidad):
        control.change(aplicar_emocion, [emocion, intensidad],
                       [estabilidad, estilo, velocidad])
    b_generar.click(generar, [audio, texto, consiente, emocion, intensidad,
                              estabilidad, similitud, estilo, velocidad],
                    [resultado, d_wav, d_mp3])
    b_guardar.click(guardar, [nombre, audio, transcripcion, consiente,
                              emocion, intensidad], lista)
    b_cargar.click(cargar, lista,
                   [audio, transcripcion, nombre, emocion, intensidad, consiente])
    b_borrar.click(borrar, [lista, seguro], [lista, seguro])

if __name__ == "__main__":
    if os.environ.get("VOXCLONE_PRUEBA"):
        sys.exit(0)  # GitHub solo comprueba que todo se importa
    cargar_modelo()
    print("3/4 Modelo listo", flush=True)
    print("4/4 Abriendo http://127.0.0.1:7860", flush=True)
    app.queue(default_concurrency_limit=1).launch(inbrowser=True)
