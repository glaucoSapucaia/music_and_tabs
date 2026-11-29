#!/bin/bash
# Instala o FFmpeg no sistema (Ubuntu/Debian/WSL)
# Necessário para o módulo de edição de vídeo (Módulo 3)

set -e

if command -v ffmpeg &>/dev/null; then
    echo "[ok] FFmpeg já instalado: $(ffmpeg -version 2>&1 | head -1)"
    exit 0
fi

echo "[info] Instalando FFmpeg..."
sudo apt-get install -y ffmpeg

echo ""
echo "[ok] FFmpeg instalado:"
ffmpeg -version 2>&1 | head -1
