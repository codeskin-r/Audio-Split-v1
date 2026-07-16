#!/bin/bash
set -e

echo "=== Separador de Audio AI - Instalacion ==="

if ! command -v ffmpeg &> /dev/null; then
    echo "ffmpeg no encontrado. Instalando..."
    if command -v apt-get &> /dev/null; then
        sudo apt-get update && sudo apt-get install -y ffmpeg
    elif command -v brew &> /dev/null; then
        brew install ffmpeg
    elif command -v pacman &> /dev/null; then
        sudo pacman -S ffmpeg
    elif command -v dnf &> /dev/null; then
        sudo dnf install ffmpeg
    else
        echo "ERROR: No se pudo instalar ffmpeg automaticamente."
        echo "Por favor instala ffmpeg manualmente: https://ffmpeg.org/download.html"
        exit 1
    fi
fi

echo "Creando entorno virtual..."
python3 -m venv venv
source venv/bin/activate

echo "Instalando dependencias..."
pip install --upgrade pip
pip install -r requirements.txt

echo ""
echo "=== Instalacion completada ==="
echo ""
echo "Uso:"
echo "  source venv/bin/activate"
echo "  python separador.py cancion.mp3"
echo ""
echo "O con atajos:"
echo "  python separador.py cancion.mp3 --gpu"
echo "  python separador.py cancion.mp3 -m htdemucs_ft"
echo "  python separador.py cancion.mp3 --merge"
echo ""
echo "Para mas ayuda:"
echo "  python separador.py --help"
