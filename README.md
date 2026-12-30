# VoxClone Studio (Windows)

> **Licencia, léelo antes de vender cuñas:** el modelo XTTS v2 usa la Coqui Public
> Model License, que solo permite uso **no comercial**, también del audio generado.
> Sirve para probar y aprender. Para publicidad pagada necesitas otro motor con licencia comercial.

## 1. Instalar (una sola vez)
1. Instala **Python 3.11** desde https://www.python.org/downloads/windows/ y marca **Add python.exe to PATH**.
2. Abre el menú Inicio, escribe `cmd`, ábrelo e instala FFmpeg: `winget install Gyan.FFmpeg`
3. Cierra esa ventana. Abre la carpeta `voxclone_studio`, escribe `cmd` en la barra de direcciones y pulsa Enter.
4. Ejecuta, línea por línea:

```
py -3.11 -m venv venv
venv\Scripts\activate
python -m pip install --upgrade pip
```

5. Instala PyTorch. **Elige solo una** línea.

Con tarjeta NVIDIA (rápido):
```
pip install torch==2.8.0 torchaudio==2.8.0 --index-url https://download.pytorch.org/whl/cu126
```
Sin tarjeta NVIDIA (lento):
```
pip install torch==2.8.0 torchaudio==2.8.0 --index-url https://download.pytorch.org/whl/cpu
```
6. Instala lo demás: `pip install -r requirements.txt`

## 2. Ejecutar (cada vez)
```
venv\Scripts\activate
python app.py
```
La primera vez descarga cerca de 2 GB y pregunta en la ventana negra si aceptas la licencia
(lee y responde `y`). Se abrirá el navegador en http://127.0.0.1:7860. No cierres la ventana negra.

## 3. Usar
1. Sube 10 a 30 segundos de tu voz: una sola persona, sin música ni ruido, hablando con energía.
2. Escribe lo que dice, marca el consentimiento y escribe tu cuña (usa `¡!`, `¿?`, `...` o `[pausa]`).
3. Elige carácter e intensidad y pulsa **GENERAR CLONACIÓN**.
4. Descarga WAV o MP3. Para conservar la voz, ponle nombre y pulsa **GUARDAR VOZ**.

## Qué esperar
- La voz se copia del audio. La transcripción solo se guarda como referencia: XTTS no la usa.
- XTTS no tiene un control real de emoción. Se logra con los parámetros y los efectos, así que
  **graba la referencia con el tono que quieres** (una voz guardada para radio, otra calmada).
- La pronunciación en español la resuelve el propio modelo. El acento y la edad pueden variar un poco.
- Cada generación suena algo distinta: si no te gusta, genera otra vez.

## Problemas comunes
- `ffmpeg` o `ffprobe` no encontrado: reinicia el computador después de instalarlo.
- Falta memoria en la tarjeta: cierra otros programas o usa la versión para procesador.
