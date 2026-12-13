#!/usr/bin/env bash
set -euo pipefail

APP_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
VENV_DIR="$APP_DIR/.venv-nn"
DESKTOP_DIR="${XDG_DATA_HOME:-$HOME/.local/share}/applications"
DESKTOP_FILE="$DESKTOP_DIR/radio-voz.desktop"
ICON_DIR="${XDG_DATA_HOME:-$HOME/.local/share}/icons/hicolor/scalable/apps"
ICON_FILE="$ICON_DIR/radio-voz.svg"

desktop_quote() {
    local value="$1"
    value="${value//\\/\\\\}"
    value="${value//\"/\\\"}"
    printf '"%s"' "$value"
}

if ! command -v python3 >/dev/null 2>&1; then
    echo "No se encontró python3. Instálalo primero con: sudo apt install python3"
    exit 1
fi

if command -v apt-get >/dev/null 2>&1; then
    if [[ "$EUID" -eq 0 ]]; then
        APT=(apt-get)
    elif command -v sudo >/dev/null 2>&1; then
        APT=(sudo apt-get)
    else
        echo "Se requieren permisos de administrador para instalar dependencias del sistema."
        exit 1
    fi
    "${APT[@]}" update
    "${APT[@]}" install -y \
        python3 python3-venv python3-pip ffmpeg pulseaudio-utils \
        libgl1 libegl1 libxkbcommon-x11-0 libdbus-1-3 libxcb-cursor0
fi

if ! python3 -c 'import sys; sys.exit(0 if sys.version_info >= (3, 10) else 1)'; then
    echo "Radio Voz necesita Python 3.10 o superior."
    exit 1
fi

if ! python3 -m venv "$VENV_DIR"; then
    echo "No se pudo crear el entorno virtual; instalando soporte venv de Debian..."
    sudo apt-get update
    sudo apt-get install -y python3-venv
    python3 -m venv "$VENV_DIR"
fi

"$VENV_DIR/bin/python" -m pip install --upgrade pip
"$VENV_DIR/bin/python" -m pip install \
    -r "$APP_DIR/requirements.txt" \
    -r "$APP_DIR/requirements-nn-lab.txt"

if [[ ! -e "$APP_DIR/config.json" ]]; then
    cp "$APP_DIR/config.example.json" "$APP_DIR/config.json"
fi

if command -v g++ >/dev/null 2>&1; then
    if ! "$APP_DIR/build_native.sh"; then
        echo "No se pudo compilar el acelerador RMS; se usará la implementación Python."
    fi
else
    echo "g++ no está instalado; se usará la implementación Python del RMS."
fi

mkdir -p "$DESKTOP_DIR" "$ICON_DIR"
install -m 644 "$APP_DIR/assets/radio-voz.svg" "$ICON_FILE"

write_launcher() {
    local destination="$1"
    cat > "$destination" <<EOF
[Desktop Entry]
Version=1.0
Type=Application
Name=Radio Voz
Comment=Panel de locución automática para Mixxx
Exec=env -u QT_QPA_PLATFORM $(desktop_quote "$VENV_DIR/bin/python") $(desktop_quote "$APP_DIR/main.py")
Icon=$APP_DIR/assets/radio-voz.svg
Terminal=false
Categories=AudioVideo;Audio;
StartupWMClass=radio-voz
EOF
    chmod 644 "$destination"
}

write_launcher "$DESKTOP_FILE"

USER_DESKTOP=""
if command -v xdg-user-dir >/dev/null 2>&1; then
    USER_DESKTOP="$(xdg-user-dir DESKTOP)"
fi
if [[ -z "$USER_DESKTOP" || ! -d "$USER_DESKTOP" ]]; then
    for candidate in "$HOME/Desktop" "$HOME/Escritorio"; do
        if [[ -d "$candidate" ]]; then
            USER_DESKTOP="$candidate"
            break
        fi
    done
fi
if [[ -n "$USER_DESKTOP" && -d "$USER_DESKTOP" ]]; then
    write_launcher "$USER_DESKTOP/radio-voz.desktop"
    chmod 755 "$USER_DESKTOP/radio-voz.desktop"
    if command -v gio >/dev/null 2>&1; then
        if ! gio set "$USER_DESKTOP/radio-voz.desktop" metadata::trusted true; then
            echo "Marca radio-voz.desktop como confiable desde el menú contextual del escritorio."
        fi
    fi
fi
if command -v update-desktop-database >/dev/null 2>&1; then
    update-desktop-database "$DESKTOP_DIR"
fi

echo "Instalación terminada."
echo "Lanzador creado en: $DESKTOP_FILE"
if [[ -n "$USER_DESKTOP" && -d "$USER_DESKTOP" ]]; then
    echo "Acceso directo creado en: $USER_DESKTOP/radio-voz.desktop"
fi
echo "Ejecuta también desde terminal con: $VENV_DIR/bin/python $APP_DIR/main.py"
