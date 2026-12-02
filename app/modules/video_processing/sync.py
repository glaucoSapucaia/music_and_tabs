"""
Detecção automática de offset de sincronia áudio/vídeo via cross-correlation.

Problema:
  O arquivo de áudio (.wav) foi gravado com um gravador separado.
  O arquivo de vídeo (.MTS/.mp4) tem sua própria trilha de áudio.
  As duas gravações começaram em instantes diferentes — o offset é desconhecido.

Solução:
  1. Extrai a trilha de áudio do vídeo (ffmpeg, mono, baixa taxa)
  2. Lê o arquivo .wav externo (mesmo rate)
  3. Calcula a cross-correlation entre um trecho do .wav e o áudio do vídeo
  4. O pico da correlação indica em que segundo do vídeo o .wav começa

O offset resultante é passado para o render como `video_offset`:
  t_music_in_video = offset
  → o scroll da tablatura só começa a rolar em t=offset no vídeo.
"""

from __future__ import annotations

import subprocess
from pathlib import Path
from typing import Optional

import numpy as np
from loguru import logger

# Taxa de amostragem para análise (baixa — só precisamos de sincronia, não qualidade)
_ANALYSIS_SR = 8000

# Duração do template: primeiros N segundos do WAV usados como "impressão digital"
_TEMPLATE_DURATION = 15  # segundos

# Duração máxima do vídeo a analisar (evita carregar horas de vídeo em RAM)
_MAX_VIDEO_DURATION = 300  # segundos


def _extract_audio(path: Path, sr: int, duration: Optional[float] = None) -> np.ndarray:
    """Extrai áudio mono float32 de qualquer arquivo via ffmpeg."""
    cmd = ["ffmpeg", "-i", str(path)]
    if duration is not None:
        cmd += ["-t", str(duration)]
    cmd += ["-ac", "1", "-ar", str(sr), "-f", "f32le", "-vn", "-"]

    result = subprocess.run(cmd, capture_output=True)
    if len(result.stdout) == 0:
        raise RuntimeError(
            f"ffmpeg não retornou áudio de '{path}'. "
            f"stderr: {result.stderr[-500:]}"
        )
    return np.frombuffer(result.stdout, dtype=np.float32).copy()


def detect_offset(
    audio_path: str | Path,
    video_path: str | Path,
    *,
    template_duration: float = _TEMPLATE_DURATION,
    max_video_duration: float = _MAX_VIDEO_DURATION,
    sr: int = _ANALYSIS_SR,
) -> float:
    """Detecta em quantos segundos o áudio externo começa dentro do vídeo.

    Usa os primeiros `template_duration` segundos do .wav como "fingerprint"
    e procura esse trecho na trilha de áudio do vídeo via cross-correlation.

    Args:
        audio_path: Arquivo de áudio externo (.wav, .mp3, etc.)
        video_path: Arquivo de vídeo com trilha de áudio (.MTS, .mp4, etc.)
        template_duration: Duração em segundos do trecho do WAV usado como template.
        max_video_duration: Limite de duração do vídeo a analisar (evita OOM).
        sr: Taxa de amostragem de análise (default 8000 Hz — suficiente para sincronia).

    Returns:
        Offset em segundos: instante no vídeo onde o áudio externo começa.

    Raises:
        RuntimeError: Se o ffmpeg não conseguir extrair áudio de algum dos arquivos.
        ValueError: Se o template for maior que o áudio disponível.
    """
    audio_path = Path(audio_path)
    video_path = Path(video_path)

    for p in [audio_path, video_path]:
        if not p.exists():
            raise FileNotFoundError(f"Arquivo não encontrado: {p}")

    logger.info(
        f"Detectando offset: '{audio_path.name}' dentro de '{video_path.name}' "
        f"(template={template_duration}s, sr={sr}Hz)"
    )

    # Extrai áudios
    wav = _extract_audio(audio_path, sr, duration=template_duration)
    vid = _extract_audio(video_path, sr, duration=max_video_duration)

    logger.debug(f"WAV: {len(wav)/sr:.1f}s  |  VID: {len(vid)/sr:.1f}s")

    template_samples = int(template_duration * sr)
    if len(wav) < template_samples:
        template_samples = len(wav)
        logger.warning(
            f"WAV mais curto que template_duration ({len(wav)/sr:.1f}s < {template_duration}s). "
            f"Usando {template_samples} amostras."
        )

    template = wav[:template_samples].copy()

    if len(vid) < len(template):
        raise ValueError(
            f"Vídeo mais curto que o template de correlação "
            f"({len(vid)/sr:.1f}s < {len(template)/sr:.1f}s)."
        )

    # Normaliza ambos para correlação robusta
    template -= template.mean()
    template_norm = np.linalg.norm(template)
    if template_norm < 1e-9:
        raise RuntimeError("Template de áudio é silêncio — impossível detectar offset.")
    template /= template_norm

    vid_norm = vid - vid.mean()
    vid_std = np.std(vid_norm)
    if vid_std < 1e-9:
        raise RuntimeError("Áudio do vídeo é silêncio — impossível detectar offset.")
    vid_norm /= vid_std

    # Cross-correlation via numpy (válido para arquivos < ~5min a 8kHz)
    corr = np.correlate(vid_norm, template, mode="valid")

    offset_samples = int(np.argmax(corr))
    offset_sec = offset_samples / sr

    # Confiança: razão pico / desvio-padrão da correlação
    confidence = float(corr[offset_samples]) / (np.std(corr) + 1e-9)

    logger.info(
        f"Offset detectado: {offset_sec:.3f}s  "
        f"(confiança: {confidence:.1f}σ)"
    )

    if confidence < 5.0:
        logger.warning(
            f"Confiança baixa ({confidence:.1f}σ < 5σ). "
            f"O offset pode estar incorreto. Use --offset para forçar um valor."
        )

    return round(offset_sec, 3)
