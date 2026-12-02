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

    # ── Detecta fim do bloco TAB (letras T/A/B à esquerda das cordas) ────────
    # As letras T/A/B formam o cluster de maior densidade vertical no início
    # do PNG. Tudo à esquerda desse cluster são textos de instrumento que não
    # devem ser confundidos com notas musicais.
    TAB_DENSE_THRESHOLD = 15   # px escuros por coluna → claramente letra TAB
    NOTE_THRESHOLD      = 3    # px escuros por coluna → nota musical
    # dark=1 ou dark=2 são as linhas horizontais das cordas (pauta), não notas
    # Nunca varre além da largura real do PNG (fixtures de teste são estreitas)
    search_limit = min(500, w)   # px: o bloco TAB nunca passa disso

    tab_block_start = None
    tab_block_end = 0
    for x in range(search_limit):
        if np.sum(arr[:, x] < 50) >= TAB_DENSE_THRESHOLD:
            tab_block_end = x
            if tab_block_start is None:
                tab_block_start = x

    if tab_block_start is None:
        tab_block_start = 0

    # Centro do bloco de letras T/A/B — âncora inicial do cursor amarelo.
    # Se o PNG não tem bloco TAB denso (fixture sintética), o centro é 0
    # e a primeira nota assume o papel da âncora.
    tab_center_px = (tab_block_start + tab_block_end) // 2

    logger.debug(
        f"Bloco TAB: x={tab_block_start}..{tab_block_end}px "
        f"(centro {tab_center_px}px)"
    )

    # ── Primeira nota: primeira coluna com dark >= NOTE_THRESHOLD após um gap ──
    # Após o bloco TAB há resíduos das letras (dark=3..11, com linhas de corda
    # dark=1..2 intercaladas). O separador real entre resíduos e notas é uma
    # sequência de colunas com dark=0 (completamente vazias — sem nem as cordas).
    # Aguarda dark=0 e então pega a próxima coluna com dark >= NOTE_THRESHOLD.
    first_note_px = None
    gap_started = False
    for x in range(tab_block_end + 1, w):
        dark = np.sum(arr[:, x] < 50)
        if dark == 0:
            gap_started = True
        elif gap_started and dark >= NOTE_THRESHOLD:
            first_note_px = x
            break

    # ── Última nota no PNG (direita → esquerda) ───────────────────────────────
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
        "tab_center_px":   tab_center_px,
        "png_width":       w,
        "png_height":      h,
        "midi_duration":   midi_duration,
    }

    logger.info(
        f"Calibração: "
        f"TAB centro x={tab_center_px}px  |  "
        f"1ª nota x={first_note_px}px@{first_note_time:.3f}s  |  "
        f"última x={last_note_px}px@{last_note_time:.3f}s  |  "
        f"escala {px_per_sec:.2f}px/s"
    )
    return result


def prepare_audio(
    audio_path: str | Path,
    video_offset: float,
    output_path: str | Path,
) -> Path:
    """
    Pré-processa o áudio externo para usar no render:
      1. Converte WAV → AAC
      2. Aplica delay = video_offset (instante no vídeo onde a música começa)
         para alinhar com a trilha visual

    Resultado: arquivo AAC pronto para ser mapeado diretamente no render,
    sem nenhum filter no áudio durante a etapa de vídeo.

    Args:
        audio_path:   Arquivo de áudio externo (.wav/.mp3)
        video_offset: Offset em segundos detectado por sync.detect_offset
        output_path:  Caminho do arquivo AAC de saída

    Returns:
        Path do arquivo AAC gerado
    """
    audio_path  = Path(audio_path)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    delay_ms = int(video_offset * 1000)
    logger.info(f"Preparando áudio: delay={video_offset:.3f}s → {output_path.name}")

    cmd = [
        "ffmpeg", "-y",
        "-i", str(audio_path),
        "-af", f"adelay={delay_ms}|{delay_ms}",
        "-c:a", "aac",
        "-b:a", "192k",
        str(output_path),
    ]

    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(
            f"ffmpeg falhou ao preparar áudio:\n{result.stderr[-2000:]}"
        )

    logger.info(f"Áudio pronto: {output_path}")
    return output_path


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
    audio_path:       str | Path | None = None,
    fast:             bool  = False,
) -> str:
    """
    Renderiza o vídeo com scroll contínuo da tablatura no rodapé.
    Sincronização calibrada por duas âncoras (primeira e última nota).

    Se audio_path for fornecido:
      - Chama prepare_audio() para converter e alinhar o WAV com o vídeo
      - Usa o AAC resultante como trilha de áudio do MP4 final
      - O filter_complex fica exclusivamente com filtros de vídeo

    Args:
        audio_path:   Áudio externo (.wav) para usar no vídeo final.
                      Se None, usa a trilha de áudio do vídeo original.
        video_offset: Offset detectado por sync.detect_offset — usado tanto para
                      sincronizar o scroll da tab quanto para alinhar o áudio externo.
        fast:         CRF 35 + ultrafast + 50% resolução para validação rápida.
    """
    video_path      = Path(video_path)
    scroll_png_path = Path(scroll_png_path)
    output_path     = Path(output_path)
    midi_path       = Path(midi_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    for p in [video_path, scroll_png_path, midi_path]:
        if not p.exists():
            raise FileNotFoundError(f"Arquivo não encontrado: {p}")

    # ── Passo 1: pré-processa áudio (separado do render de vídeo) ────────────
    prepared_audio: Path | None = None
    if audio_path is not None:
        audio_path = Path(audio_path)
        if not audio_path.exists():
            raise FileNotFoundError(f"Áudio não encontrado: {audio_path}")
        prepared_audio = output_path.parent / f"_audio_tmp_{output_path.stem}.aac"
        prepare_audio(audio_path, video_offset, prepared_audio)

    # ── Passo 2: render de vídeo ─────────────────────────────────────────────
    if fast:
        crf = 35
        encode_preset = "ultrafast"
        scale_factor  = 0.5
        logger.info("Modo --fast ativado: CRF=35, ultrafast, escala 50%")
    else:
        encode_preset = "fast"
        scale_factor  = 1.0

    logger.info(f"Renderizando: {video_path.name}")

    info  = _get_video_info(video_path)
    vid_w = int(info["width"]  * scale_factor)
    vid_h = int(info["height"] * scale_factor)
    vid_w += vid_w % 2
    vid_h += vid_h % 2

    tab_h   = int(vid_h * tab_height_ratio)
    total_h = vid_h + tab_h
    if total_h % 2 != 0:
        total_h += 1

    cal = calibrate_scroll(scroll_png_path, midi_path)
    png_w         = cal["png_width"]
    png_h         = cal["png_height"]
    first_note_px = cal["first_note_px"]
    first_note_t  = cal["first_note_time"]
    px_per_sec    = cal["px_per_sec"]
    # Fallback: sem bloco TAB detectado, o cursor inicia no meio do caminho
    # entre a borda esquerda e a 1ª nota.
    tab_center_px = cal.get("tab_center_px", max(0, first_note_px // 2))

    scale        = tab_h / png_h
    scaled_w     = int(png_w * scale)
    first_px_s   = int(first_note_px * scale)
    px_per_sec_s = px_per_sec * scale
    tab_center_s = int(tab_center_px * scale)

    max_crop    = max(0, scaled_w - vid_w)
    scroll_ceil = max_crop

    t_base = f"(t-{video_offset:.4f})" if video_offset > 0 else "t"

    # Scroll começa em 0 (mostra o cabeçalho) e avança a partir da primeira nota.
    # Antes de first_note_t o crop fica parado em 0; depois rola com as notas.
    # Âncora: lead_px = distância do centro do TAB até a 1ª nota, de modo que
    # a 1ª nota fique exatamente sob o cursor (que inicia sobre o TAB).
    lead_px = first_px_s - tab_center_s
    crop_x = (
        f"\\'min(max(0\\, "
        f"{lead_px}+{px_per_sec_s:.4f}*({t_base}-{first_note_t:.4f}))\\, "
        f"{scroll_ceil})\\'"
    )

    logger.info(
        f"Layout: {vid_w}×{vid_h}+{tab_h}={vid_w}×{total_h}  |  "
        f"Rolo: {png_w}×{png_h}→{scaled_w}×{tab_h}  |  "
        f"Scroll: 0→{scroll_ceil}px @ {px_per_sec_s:.1f}px/s  |  "
        f"1ª nota em x={first_px_s}px @ t={first_note_t:.3f}s"
    )

    alpha_val  = round(alpha, 3)
    cursor_max = vid_w - cursor_width - 4

    # Posição absoluta da nota no PNG escalado (pode ser negativa antes da música)
    note_x     = f"({first_px_s}+{px_per_sec_s:.4f}*({t_base}-{first_note_t:.4f}))"
    # Crop dinâmico: igual ao crop_x mas sem as aspas escapadas (para aritmética interna)
    crop_x_dyn = f"min(max(0, {lead_px}+{px_per_sec_s:.4f}*({t_base}-{first_note_t:.4f})), {scroll_ceil})"
    # Cursor: nota corrente relativa ao crop, mas nunca à esquerda do centro do
    # TAB (onde ele inicia). Como o crop é ancorado com lead_px, enquanto a
    # faixa rola a nota corrente fica sempre sob o cursor em x=tab_center_s —
    # sem salto, sem transição, o cursor simplesmente acompanha a rolagem.
    # Quando o crop atinge o teto (fim da faixa), o cursor segue avançando
    # para a direita até o fim da imagem.
    cursor_x_expr = f"min(max({note_x}-({crop_x_dyn}), {tab_center_s}), {cursor_max})"

    # filter_complex: apenas vídeo — sem nenhum filtro de áudio
    filter_complex = (
        (f"[0:v]scale={vid_w}:{vid_h}[vid_scaled];[vid_scaled]" if fast else "[0:v]")
        + f"pad={vid_w}:{total_h}:0:0:color={DEFAULT_BG_COLOR}[padded];"
        f"[1:v]scale={scaled_w}:{tab_h}[scaled];"
        f"[scaled]crop={vid_w}:{tab_h}:{crop_x}:0[cropped];"
        f"[cropped]format=rgba,colorchannelmixer=aa={alpha_val}[tab_alpha];"
        f"[padded][tab_alpha]overlay=0:{vid_h}[with_tab];"
        f"color={cursor_color}@0.95:size={cursor_width}x{tab_h}:rate=1[cur];"
        f"[with_tab][cur]overlay=x='{cursor_x_expr}':y={vid_h}[final]"
    )

    # Inputs: vídeo (0) + PNG (1) + áudio preparado (2, se houver)
    cmd = [
        "ffmpeg", "-y",
        "-i", str(video_path),
        "-loop", "1", "-i", str(scroll_png_path),
    ]

    if prepared_audio is not None:
        cmd += ["-i", str(prepared_audio)]
        audio_map   = "2:a"
        audio_codec = "copy"   # já é AAC — copia direto, sem recodificar
        audio_extra = []
    else:
        audio_map   = "0:a"
        audio_codec = "copy"
        audio_extra = []

    cmd += [
        "-filter_complex", filter_complex,
        "-map", "[final]",
        "-map", audio_map,
        "-c:v", "libx264",
        "-crf", str(crf),
        "-preset", encode_preset,
        "-c:a", audio_codec,
        *audio_extra,
        "-shortest",
        "-movflags", "+faststart",
        str(output_path),
    ]

    logger.info("Executando FFmpeg (vídeo)...")
    logger.debug("Cmd: " + " ".join(cmd))

    result = subprocess.run(cmd, capture_output=True, text=True)

    # Remove AAC temporário
    if prepared_audio and prepared_audio.exists():
        prepared_audio.unlink()

    if result.returncode != 0:
        logger.error(f"FFmpeg stderr:\n{result.stderr[-3000:]}")
        raise RuntimeError(f"FFmpeg falhou (código {result.returncode}).")

    size_mb = output_path.stat().st_size / 1024 / 1024
    logger.info(f"Renderizado: {output_path}  ({size_mb:.1f} MB)")
    return str(output_path)
