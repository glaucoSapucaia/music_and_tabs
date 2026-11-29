#!/bin/bash
# Instala o MuseScore 4 (AppImage) no WSL/Linux.
#
# O AppImage é um executável único — não precisa de instalação no sistema.
# É baixado em ~/Applications/ e um symlink é criado em ~/.local/bin/mscore4.
#
# Uso:
#   bash app/scripts/install_musescore.sh
#
# Após a instalação, verifique com:
#   mscore4 --version

set -e

INSTALL_DIR="$HOME/Applications"
BIN_DIR="$HOME/.local/bin"
APPIMAGE_NAME="MuseScore4.AppImage"
APPIMAGE_PATH="$INSTALL_DIR/$APPIMAGE_NAME"
SYMLINK_PATH="$BIN_DIR/mscore4"

# ── Detecta versão e URL mais recentes via GitHub API ────────────────────────
echo "[info] Consultando versão mais recente do MuseScore..."

RELEASE_JSON=$(curl -s "https://api.github.com/repos/musescore/MuseScore/releases/latest")
VERSION=$(echo "$RELEASE_JSON" | python3 -c "import json,sys; print(json.load(sys.stdin)['tag_name'])")
DOWNLOAD_URL=$(echo "$RELEASE_JSON" | python3 -c "
import json, sys
assets = json.load(sys.stdin)['assets']
for a in assets:
    if 'x86_64.AppImage' in a['name'] and not a['name'].endswith('.zsync'):
        print(a['browser_download_url'])
        break
")

if [ -z "$DOWNLOAD_URL" ]; then
    echo "[erro] Não foi possível encontrar o AppImage x86_64. Verifique sua conexão."
    exit 1
fi

echo "[info] Versão: $VERSION"
echo "[info] URL: $DOWNLOAD_URL"

# ── Instala dependências do sistema (necessárias no WSL headless) ────────────
echo "[info] Instalando dependências do sistema..."
sudo apt-get install -y \
    libasound2t64 \
    libnss3 \
    libgl1 \
    libjack-jackd2-0 \
    libxcb-xinerama0 \
    libxcb-icccm4 \
    libxcb-image0 \
    libxcb-keysyms1 \
    libxcb-render-util0 \
    2>&1 | grep -E "^(Setting up|already|Err)" || true

# ── Verifica se já está instalado ───────────────────────────────────────────
if [ -f "$APPIMAGE_PATH" ] && [ -L "$SYMLINK_PATH" ]; then
    INSTALLED=$("$SYMLINK_PATH" --version 2>/dev/null | head -1 || echo "desconhecida")
    echo "[ok] MuseScore já instalado: $INSTALLED"
    echo "     Para reinstalar, delete $APPIMAGE_PATH e rode novamente."
    exit 0
fi

# ── Cria diretórios ──────────────────────────────────────────────────────────
mkdir -p "$INSTALL_DIR" "$BIN_DIR"

# ── Baixa o AppImage ─────────────────────────────────────────────────────────
echo "[info] Baixando MuseScore $VERSION..."
curl -L --progress-bar "$DOWNLOAD_URL" -o "$APPIMAGE_PATH"
chmod +x "$APPIMAGE_PATH"

# ── WSL: AppImage precisa do --appimage-extract pois FUSE geralmente não está disponível
echo "[info] Verificando suporte a FUSE no WSL..."
if "$APPIMAGE_PATH" --version &>/dev/null; then
    echo "[info] FUSE disponível, AppImage roda diretamente."
    ln -sf "$APPIMAGE_PATH" "$SYMLINK_PATH"
else
    echo "[info] FUSE não disponível (comum no WSL). Extraindo AppImage..."
    EXTRACT_DIR="$INSTALL_DIR/MuseScore4.AppDir"
    rm -rf "$EXTRACT_DIR"
    cd "$INSTALL_DIR"
    "$APPIMAGE_PATH" --appimage-extract >/dev/null
    mv "$INSTALL_DIR/squashfs-root" "$EXTRACT_DIR"

    # Cria wrapper que aponta para o binário extraído
    cat > "$SYMLINK_PATH" << 'EOF'
#!/bin/bash
# Wrapper do MuseScore 4 (AppImage extraído para WSL)
exec "$HOME/Applications/MuseScore4.AppDir/AppRun" "$@"
EOF
    chmod +x "$SYMLINK_PATH"
fi

# ── Garante que ~/.local/bin está no PATH ────────────────────────────────────
if ! echo "$PATH" | grep -q "$BIN_DIR"; then
    echo ""
    echo "[aviso] $BIN_DIR não está no seu PATH."
    echo "        Adicione ao ~/.bashrc ou ~/.zshrc:"
    echo "        export PATH=\"\$HOME/.local/bin:\$PATH\""
fi

# ── Verifica instalação ──────────────────────────────────────────────────────
echo ""
if "$SYMLINK_PATH" --version &>/dev/null; then
    echo "[ok] MuseScore instalado com sucesso:"
    "$SYMLINK_PATH" --version 2>&1 | head -2
else
    echo "[aviso] Instalado em $SYMLINK_PATH mas --version falhou."
    echo "        Isso pode ser normal no WSL headless — o binário ainda deve funcionar"
    echo "        para conversão de arquivos via: mscore4 -o saida.pdf entrada.mid"
fi

echo ""
echo "Teste com:"
echo "  mscore4 --version"
echo "  mscore4 -o /tmp/test.pdf app/output/midi/conversa.mid"
