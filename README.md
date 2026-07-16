# Separador de Audio AI

Separa voz e instrumental de canciones usando IA (Demucs - Meta Research).

## Instalacion

```bash
chmod +x setup.sh
./setup.sh
```

Requisitos: Python 3.9+, ffmpeg

## Uso

```bash
source venv/bin/activate

# Basico - separa en vocals, drums, bass, other
python separador.py cancion.mp3

# Mejor calidad (fine-tuned)
python separador.py cancion.mp3 -m htdemucs_ft

# Solo vocals e instrumental
python separador.py cancion.mp3 --stems vocals other

# Con GPU (mas rapido)
python separador.py cancion.mp3 --gpu

# Mezclar stems en un solo archivo
python separador.py cancion.mp3 --merge --pesos vocals=1.5 other=0.3

# Procesar toda una carpeta
python separador.py /ruta/carpeta/

# Listar modelos
python separador.py --list-models

# Verificar dependencias
python separador.py --check
```

## Modelos

| Modelo | Descripcion | Stems |
|--------|-------------|-------|
| `htdemucs` | Hybrid Transformer base (rapido) | vocals, drums, bass, other |
| `htdemucs_ft` | Hybrid Transformer fine-tuned (mejor calidad) | vocals, drums, bass, other |
| `mdx_extra` | MDX-Net (alternativa de alta calidad) | vocals, drums, bass, other |
| `htdemucs_6s` | 6 stems detallado | vocals, drums, bass, guitar, piano, other |

## Opciones

| Flag | Descripcion | Default |
|------|-------------|---------|
| `-o, --output` | Directorio de salida | `separated` |
| `-m, --model` | Modelo a usar | `htdemucs` |
| `--stems` | Stems especificos | todos |
| `--segment` | Segmento en segundos | 7 |
| `--overlap` | Overlap entre segmentos | 0.25 |
| `--gpu` | Forzar GPU | auto |
| `--cpu` | Forzar CPU | - |
| `--bitrate` | Bitrate MP3 | 320 |
| `--merge` | Mezclar stems | - |
| `--pesos` | Pesos para mezcla | - |

## Formatos soportados

MP3, WAV, FLAC, OGG, M4A, AAC, WMA, AIFF

## Requisitos del sistema

- Python 3.9+
- ffmpeg
- GPU NVIDIA recomendada (funciona en CPU pero es mas lento)
- ~2GB RAM para archivos cortos, ~4GB+ para canciones largas
# Audio-Split-v1
