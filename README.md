# Radio Voz

Panel auxiliar de locuciones para Mixxx, escrito en Python. Usa los MP3 locales
de `Time`, `Temperature` y `Humidity`; consulta Open-Meteo y puede exportar
`hora_actual.mp3`, `clima_actual.mp3` y `boletin_actual.mp3` a la carpeta
configurada en la aplicación.

## Requisitos y ejecución

- Python 3.10 o superior.
- Deepin OS / Debian: como usuario normal, ejecuta `chmod +x instalar_linux.sh`
  y luego `./instalar_linux.sh` (no uses `sudo` para el script). El instalador
  pedirá permisos para apt y crea `.venv`, instala las bibliotecas
  del sistema, FFmpeg, una configuración local si no existe, el icono y
  lanzadores de `Radio Voz` en el menú y el escritorio. El lanzador elimina
  un posible `QT_QPA_PLATFORM` inválido heredado del entorno.

La aplicación permanece en Python/PySide6. El cálculo de RMS tiene un
acelerador C++ opcional, sin dependencias Python adicionales:

```sh
./build_native.sh
.venv/bin/python main.py
```

El binario queda en `build/native/` (ignorado por Git); si no se compila o no
está disponible, se usa automáticamente el mismo cálculo en Python. Para
limpiar el acelerador basta con borrar `build/`.

La carpeta de audios puede indicarse desde Preferencias. Si se deja vacía, Radio
Voz busca `~/Desktop/Audios_Radio`, `~/Escritorio/Audios_Radio` y finalmente
la carpeta del programa; debe contener las tres carpetas de clips.

## Mixxx y monitor de salida en Deepin

Para detectar el silencio de fin de pista, habilita **Monitorear salida Mixxx**
en Radio Voz. En Linux el monitor usa la fuente `.monitor` de la salida
predeterminada de PulseAudio o PipeWire-Pulse con `pactl` y `parec` (instalados
por `pulseaudio-utils`). En Mixxx selecciona como salida maestra la misma salida
predeterminada de Deepin que está usando el escritorio.

Puedes comprobar el servidor y las fuentes con:

```sh
pactl info
pactl get-default-sink
pactl list short sources
```

La fuente de captura normalmente aparece como `<salida>.monitor`. Si no existe,
comprueba que PulseAudio o PipeWire-Pulse esté activo y reinicia Radio Voz. El
monitor solo observa niveles; no cambia ni captura el audio de voz. Si la fuente
no está disponible, los disparos manuales, atajos y programador siguen
funcionando; deja apagado **Disparar al terminar música** hasta resolverlo.

El monitor calcula RMS en ventanas de 100 ms. La detección requiere mantener el
nivel por debajo del umbral durante el hold-time; una banda de histéresis de
3 dB evita que fluctuaciones cortas alrededor del umbral reinicien AutoDJ. Si
regresa actividad durante la espera, la locución pendiente se cancela.

La IA adaptativa es local y ligera. Sus propuestas de umbral RMS, hold-time,
espera y cooldown se registran con el motivo estadístico; **Aplicar parámetros
IA automáticamente** queda separado de la opción que permite ejecutar acciones
sugeridas por IA. Con la primera opción apagada se observan las propuestas sin
alterar los valores manuales. Los parámetros adaptativos están acotados a
−65…−35 dBFS, 3…20 s de hold-time, 1…15 s de espera y 30…300 s de cooldown.
El disparo automático al fin de pista y la ejecución automática de acciones
deben probarse primero con el nivel de salida de la cabina. La memoria local se
guarda en `ai_memory.json` dentro de la carpeta de caché del usuario; apagar la
IA conserva la memoria y restablece los parámetros manuales.
Las locuciones horarias tienen un intervalo mínimo de 55 minutos. Si pasan más
de 3 horas sin una locución horaria, la IA puede recuperarla en el próximo
fin de pista apropiado para evitar repeticiones excesivas.

## Estadísticas y archivos locales

Abre **Estadísticas** desde el panel principal o ejecuta, de forma independiente:

```sh
.venv/bin/python stats_panel.py
```

Los gráficos se redibujan cada tres segundos y el registro local JSONL guarda
como máximo 2 MiB / 8.000 eventos en
`${XDG_STATE_HOME:-~/.local/state}/radio-voz/session_stats.jsonl`. Incluye
muestras RMS limitadas a una por segundo, silencios, transiciones, parámetros,
acciones, cortes y esperas por cooldown; las medias Beta de acciones son una
aproximación global basada en ese historial local.

En Wayland se solicita una superficie con transparencia para el compositor; en
X11 y otros entornos se usa el tema opaco de respaldo. Qt no ofrece una API
genérica para solicitar blur de fondo a todos los compositores Linux, así que
no se finge desenfoque cuando no está disponible.

`config.json`, memoria IA, caches, exportaciones, entornos virtuales y binarios
de compilación se consideran locales y están excluidos por `.gitignore`.
`config.example.json` es la plantilla neutral para GitHub. El archivo CHM
heredado y el directorio `Lang/` no tienen referencias en el código y se
ignoran, pero no se eliminan del árbol de trabajo.

Atajos: `F1` Hora, `F2` Temperatura, `F3` Humedad, `F4` Boletín y `Esc` Detener.
