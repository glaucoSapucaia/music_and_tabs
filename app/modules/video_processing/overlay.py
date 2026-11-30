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

    # max_crop: posição máxima do crop (tab para de rolar quando crop_x = max_crop)
    # Usado como teto do crop E como ponto de disparo do cursor.
    # Nota: max_crop pode ser < last_px_s quando o PNG é mais largo que o vídeo,
    # mas a última nota está dentro da área visível — isso é exatamente o caso aqui.
    # Usar last_px_s como teto causaria: tab para (crop = max_crop) mas cursor só
    # começa a avançar 18s depois (quando note_x cruza last_px_s). Bug corrigido.
    max_crop = max(0, scaled_w - vid_w)
    scroll_ceil = max_crop  # teto unificado: mesmo valor para crop e cursor

    t_base = f"(t-{video_offset:.4f})" if video_offset > 0 else "t"

    # crop_x: segue a nota de first_px_s até scroll_ceil, depois trava.
    crop_x = (
        f"\\'min(max({first_px_s}\\, "
        f"{first_px_s}+{px_per_sec_s:.4f}*({t_base}-{first_note_t:.4f}))\\, "
        f"{scroll_ceil})\\'"
    )

    logger.info(
        f"Layout: {vid_w}×{vid_h}+{tab_h}={vid_w}×{total_h}  |  "
        f"Rolo: {png_w}×{png_h}→{scaled_w}×{tab_h}  |  "
        f"Scroll: {first_px_s}→{scroll_ceil}px @ {px_per_sec_s:.1f}px/s"
    )

    alpha_val  = round(alpha, 3)
    cursor_max = vid_w - cursor_width - 4

    # Cursor dinâmico via overlay (overlay avalia 't' por frame; drawbox não).
    #
    # Lógica em duas fases:
    #   note_x(t)  = first_px_s + px_per_sec_s * (t - first_note_t)  [sem clamp]
    #   crop_x(t)  = clamp(note_x, first_px_s, scroll_ceil)          [igual ao crop]
    #   cursor_x   = clamp(note_x - crop_x, 0, cursor_max)
    #     → Fase scroll (note_x < scroll_ceil): crop acompanha → cursor ≈ 0 (esquerda)
    #     → Fase final  (note_x ≥ scroll_ceil): crop trava     → cursor avança
    #
    # scroll_ceil = max_crop: o cursor começa a avançar exatamente quando
    # a tab para de rolar visualmente — não quando a última nota é atingida.
    note_x     = f"({first_px_s}+{px_per_sec_s:.4f}*({t_base}-{first_note_t:.4f}))"
    crop_x_dyn = f"min(max({first_px_s}, {note_x}), {scroll_ceil})"
    cursor_x_expr = f"min(max(0, {note_x}-({crop_x_dyn})), {cursor_max})"

    filter_complex = (
        f"[0:v]pad={vid_w}:{total_h}:0:0:color={DEFAULT_BG_COLOR}[padded];"
        f"[1:v]scale={scaled_w}:{tab_h}[scaled];"
        f"[scaled]crop={vid_w}:{tab_h}:{crop_x}:0[cropped];"
        f"[cropped]format=rgba,colorchannelmixer=aa={alpha_val}[tab_alpha];"
        f"[padded][tab_alpha]overlay=0:{vid_h}[with_tab];"
        # Cursor: retângulo colorido posicionado via overlay (avalia t por frame).
        f"color={cursor_color}@0.95:size={cursor_width}x{tab_h}:rate=1[cur];"
        f"[with_tab][cur]overlay=x='{cursor_x_expr}':y={vid_h}"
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
