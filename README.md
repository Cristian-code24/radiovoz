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
Los botones **Me gustó** y **No me gustó** actualizan las preferencias locales;
cada sugerencia o locución admite una sola valoración para evitar duplicar
recompensas.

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

## Prototipo neuronal local (solo laboratorio)

El laboratorio MLP es una simulación independiente de la aplicación de cabina:
no reproduce audio ni activa transmisión. Registra acciones y feedback en
`${XDG_CACHE_HOME:-~/.cache}/radio-voz/nn_lab/events.jsonl`, entrena un MLP en CPU
y guarda el modelo local `nn_bandit.pt`. La pérdida de la última ejecución se
conserva en `train_metrics.json`.
Sus recomendaciones siempre quedan subordinadas al máximo por hora, cooldown y
la prohibición de disparar durante una pista. No reemplaza ni modifica los
límites seguros de cabina.

La actividad de cabina (locuciones, cortes y niveles RMS) se conserva en
`${XDG_STATE_HOME:-~/.local/state}/radio-voz/session_stats.jsonl`. Al reiniciar,
Estadísticas restaura la vista activa desde ese historial. **Nueva sesión /
Limpiar vista** inicia un corte visual sin borrar ese historial, `events.jsonl`
ni `nn_bandit.pt`. La memoria acumulada de la IA adaptativa se guarda en
`${XDG_CACHE_HOME:-~/.cache}/radio-voz/ai_memory.json`.

Instala las dependencias de Radio Voz y del laboratorio en el entorno aislado
`.venv-nn` y ejecuta las pruebas:

```sh
python3 -m venv .venv-nn
.venv-nn/bin/python -m pip install -r requirements.txt -r requirements-nn-lab.txt
.venv-nn/bin/python -m unittest test_nn_lab.py test_live_nn_view.py test_viz_stats.py test_session_stats.py test_adaptive_ai.py
```

El acceso directo de Radio Voz usa este mismo entorno. Inicia la aplicación con:

```sh
.venv-nn/bin/python main.py
```

Inicia la consola de simulación con:

```sh
.venv-nn/bin/python demo_lab.py
```

La sección **Estadísticas** de Radio Voz incluye la pestaña **Red neuronal / Lab NN**
con controles, visor en vivo y gráficos. Para abrir directamente esa misma
ventana en el entorno aislado:

```sh
.venv-nn/bin/python stats_panel.py
```

La pestaña refresca la red cada 280 ms solo mientras está activa, entrena en un
hilo de trabajo y muestra estado vacío si todavía no hay datos. También se puede
usar el modo de terminal (`.venv-nn/bin/python demo_lab.py`). Sus comandos son `track_end`,
`launch ACTION`, `playing on|off`, `finish`,
`like`, `dislike`, `stop`, `restart` y `train`. El disparador periódico está
apagado por defecto; `--interval-30s` lo habilita explícitamente solo para
pruebas locales. Para entrenar desde la terminal:

```sh
.venv-nn/bin/python train_nn.py
```

El entrenamiento se puede repetir desde cero o usar `--incremental` para
continuar desde un checkpoint válido. Las muestras insuficientes para la
recomendación neuronal (<30) usan una acción determinista de respaldo; un modelo
ausente o inválido también deja disponible ese fallback. Cada entrenamiento
guarda la curva por época en `train_metrics.json` y genera las gráficas de
recompensa, frecuencia por hora y RMS dentro de `nn_dashboard/`.
