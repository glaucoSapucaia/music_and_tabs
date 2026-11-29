"""
Módulo de overlay dinâmico da tablatura no vídeo — modo scroll calibrado.

Layout:
  ┌─────────────────────────┐
  │                         │
  │        vídeo            │
  │                         │
  ├─────────────────────────┤
  │ ▌  ...tab rolando...    │  ← cursor dourado fixo na borda esquerda
  └─────────────────────────┘

Calibração por duas âncoras:
  - Detecta pixel X da PRIMEIRA nota no PNG  → mapeia com t da 1ª nota do MIDI
  - Detecta pixel X da ÚLTIMA nota no PNG    → mapeia com t da última nota do MIDI
  - Escala px/s = (last_px - first_px) / (last_t - first_t)
  - Garante sincronização precisa do início ao fim
"""

import json
import subprocess
from pathlib import Path

from loguru import logger


DEFAULT_TAB_HEIGHT_RATIO = 0.22
DEFAULT_ALPHA            = 0.88
DEFAULT_BG_COLOR         = "0x1a1a1a"
DEFAULT_CURSOR_COLOR     = "0xFFD700"
DEFAULT_CURSOR_WIDTH     = 4
DEFAULT_OUTPUT_CRF       = 18


def _get_video_info(video_path: Path) -> dict:
    result = subprocess.run(
        [
            "ffprobe", "-v", "error",
            "-select_streams", "v:0",
            "-show_entries", "stream=width,height,r_frame_rate",
            "-show_entries", "format=duration",
            "-of", "json",
            str(video_path),
        ],
        capture_output=True, text=True,
    )
    data = json.loads(result.stdout)
    stream = data["streams"][0]
    num, den = stream["r_frame_rate"].split("/")
    return {
        "width":    int(stream["width"]),
        "height":   int(stream["height"]),
        "duration": float(data["format"]["duration"]),
        "fps":      float(num) / float(den),
    }


def calibrate_scroll(
    scroll_png_path: str | Path,
    midi_path: str | Path,
) -> dict:
    """
    Calibra via duas âncoras: primeira nota e última nota.

    PNG[first_note_px] ↔ MIDI[first_note_time]
    PNG[last_note_px]  ↔ MIDI[last_note_time]

    A escala px/s é derivada desse intervalo — precisa do início ao fim.
    """
    import numpy as np
    from PIL import Image
    import pretty_midi

    img = Image.open(Path(scroll_png_path)).convert("L")
    arr = np.array(img)
    h, w = arr.shape

    # Primeira nota no PNG (esquerda → direita)
    first_note_px = None
    for x in range(w):
        if np.sum(arr[:, x] < 50) >= 3:
            first_note_px = x
            break

    # Última nota no PNG (direita → esquerda)
    last_note_px = None
    for x in range(w - 1, 0, -1):
        if np.sum(arr[:, x] < 50) >= 3:
            last_note_px = x
            break

    if first_note_px is None or last_note_px is None:
        raise RuntimeError("Não foi possível detectar notas no PNG de rolo.")

    # MIDI: primeira e última nota
    mid = pretty_midi.PrettyMIDI(str(midi_path))
    all_notes = sorted(
        [n for inst in mid.instruments for n in inst.notes],
        key=lambda n: n.start,
    )
    if not all_notes:
        raise RuntimeError("MIDI sem notas.")

    first_note_time = all_notes[0].start
    last_note_time  = all_notes[-1].end
    midi_duration   = mid.get_end_time()

    # Escala: pixels musicais / duração musical
    px_musical   = last_note_px  - first_note_px
    time_musical = last_note_time - first_note_time
    px_per_sec   = px_musical / time_musical

    result = {
        "first_note_px":   first_note_px,
        "last_note_px":    last_note_px,
        "first_note_time": first_note_time,
        "last_note_time":  last_note_time,
        "px_per_sec":      px_per_sec,
        "png_width":       w,
        "png_height":      h,
        "midi_duration":   midi_duration,
    }

    logger.info(
        f"Calibração: "
        f"1ª nota x={first_note_px}px@{first_note_time:.3f}s  |  "
        f"última x={last_note_px}px@{last_note_time:.3f}s  |  "
        f"escala {px_per_sec:.2f}px/s"
    )
    return result


def render(
    video_path:       str | Path,
    scroll_png_path:  str | Path,
    output_path:      str | Path,
    midi_path:        str | Path,
    tab_height_ratio: float = DEFAULT_TAB_HEIGHT_RATIO,
    alpha:            float = DEFAULT_ALPHA,
    cursor_color:     str   = DEFAULT_CURSOR_COLOR,
    cursor_width:     int   = DEFAULT_CURSOR_WIDTH,
    crf:              int   = DEFAULT_OUTPUT_CRF,
    video_offset:     float = 0.0,
) -> str:
    """
    Renderiza o vídeo com scroll contínuo da tablatura no rodapé.
    Sincronização calibrada por duas âncoras (primeira e última nota).
    """
    video_path      = Path(video_path)
    scroll_png_path = Path(scroll_png_path)
    output_path     = Path(output_path)
    midi_path       = Path(midi_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    for p in [video_path, scroll_png_path, midi_path]:
        if not p.exists():
            raise FileNotFoundError(f"Arquivo não encontrado: {p}")

    logger.info(f"Renderizando: {video_path.name}")

    # Layout
    info  = _get_video_info(video_path)
    vid_w = info["width"]
    vid_h = info["height"]

    tab_h   = int(vid_h * tab_height_ratio)
    total_h = vid_h + tab_h
    if total_h % 2 != 0:
        total_h += 1

    # Calibração por duas âncoras
    cal = calibrate_scroll(scroll_png_path, midi_path)
    png_w          = cal["png_width"]
    png_h          = cal["png_height"]
    first_note_px  = cal["first_note_px"]
    last_note_px   = cal["last_note_px"]
    first_note_t   = cal["first_note_time"]
    last_note_t    = cal["last_note_time"]
    px_per_sec     = cal["px_per_sec"]

    # Fator de escala do redimensionamento do PNG para tab_h
    scale = tab_h / png_h
    scaled_w      = int(png_w    * scale)
    first_px_s    = int(first_note_px * scale)
    last_px_s     = int(last_note_px  * scale)
    px_per_sec_s  = px_per_sec * scale

    # O crop vai de first_px_s (t=first_note_t) até last_px_s (t=last_note_t)
    # Clampado para não ultrapassar os limites do PNG redimensionado
    max_crop = max(0, scaled_w - vid_w)

    t_base = f"(t-{video_offset:.4f})" if video_offset > 0 else "t"

    # Fórmula do crop:
    #   posição = first_px_s + px_per_sec_s * (t - first_note_t)
    #   antes de first_note_t → trava em first_px_s
    #   depois de last_note_t  → trava em last_px_s (via min)
    crop_x = (
        f"\\'min(max({first_px_s}\\, "
        f"{first_px_s}+{px_per_sec_s:.4f}*({t_base}-{first_note_t:.4f}))\\, "
        f"{last_px_s})\\'"
    )

    cursor_x = 8

    logger.info(
        f"Layout: {vid_w}×{vid_h}+{tab_h}={vid_w}×{total_h}  |  "
        f"Rolo: {png_w}×{png_h}→{scaled_w}×{tab_h}  |  "
        f"Scroll: {first_px_s}→{last_px_s}px @ {px_per_sec_s:.1f}px/s"
    )

    alpha_val = round(alpha, 3)

    filter_complex = (
        f"[0:v]pad={vid_w}:{total_h}:0:0:color={DEFAULT_BG_COLOR}[padded];"
        f"[1:v]scale={scaled_w}:{tab_h}[scaled];"
        f"[scaled]crop={vid_w}:{tab_h}:{crop_x}:0[cropped];"
        f"[cropped]format=rgba,colorchannelmixer=aa={alpha_val}[tab_alpha];"
        f"[padded][tab_alpha]overlay=0:{vid_h}[with_tab];"
        f"[with_tab]drawbox="
        f"x={cursor_x}:y={vid_h}:w={cursor_width}:h={tab_h}:"
        f"color={cursor_color}@0.95:t=fill"
        f"[final]"
    )

    cmd = [
        "ffmpeg", "-y",
        "-i", str(video_path),
        "-loop", "1", "-i", str(scroll_png_path),
        "-filter_complex", filter_complex,
        "-map", "[final]",
        "-map", "0:a",
        "-c:v", "libx264",
        "-crf", str(crf),
        "-preset", "fast",
        "-c:a", "copy",
        "-shortest",
        "-movflags", "+faststart",
        str(output_path),
    ]

    logger.info("Executando FFmpeg...")
    logger.debug("Cmd: " + " ".join(cmd))

    result = subprocess.run(cmd, capture_output=True, text=True)

    if result.returncode != 0:
        logger.error(f"FFmpeg stderr:\n{result.stderr[-3000:]}")
        raise RuntimeError(f"FFmpeg falhou (código {result.returncode}).")

    size_mb = output_path.stat().st_size / 1024 / 1024
    logger.info(f"Renderizado: {output_path}  ({size_mb:.1f} MB)")
    return str(output_path)
