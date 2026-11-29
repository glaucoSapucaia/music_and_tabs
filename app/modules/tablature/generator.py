"""
Módulo de geração de partitura e tablatura a partir de arquivos MIDI usando MuseScore 4.

Gera três formatos a partir de um .mid:
  - PDF  → download / visualização completa
  - PNG  → páginas individuais para overlay dinâmico no vídeo (Módulo 3)
  - MusicXML → formato estruturado para edições futuras

Para tablatura de violão use mode='tab' — delega para guitar_tab.py.

Requer o MuseScore 4 instalado:
  bash app/scripts/install_musescore.sh
"""

import shutil
import subprocess
from pathlib import Path

from loguru import logger


# Nomes de binário a tentar, em ordem de preferência
_MUSESCORE_CANDIDATES = ["mscore4", "musescore4", "mscore"]


def _find_musescore() -> str:
    """Localiza o binário do MuseScore no PATH. Levanta RuntimeError se não encontrar."""
    for candidate in _MUSESCORE_CANDIDATES:
        path = shutil.which(candidate)
        if path:
            return path
    raise RuntimeError(
        "MuseScore não encontrado. Instale com:\n"
        "  bash app/scripts/install_musescore.sh"
    )


def _run_musescore(binary: str, midi_path: Path, output_path: Path) -> None:
    """Executa o MuseScore para converter MIDI em um formato de saída."""
    result = subprocess.run(
        [binary, "-o", str(output_path), str(midi_path)],
        capture_output=True,
        text=True,
    )
    # MuseScore escreve avisos de lib no stdout mesmo com sucesso — ignora
    if result.returncode != 0:
        raise RuntimeError(
            f"MuseScore falhou (código {result.returncode}):\n"
            f"{result.stdout}\n{result.stderr}"
        )


def generate(
    midi_path: str | Path,
    output_dir: str | Path,
    output_stem: str | None = None,
    formats: list[str] | None = None,
    musescore_bin: str | None = None,
    mode: str = "score",
) -> dict:
    """
    Gera partitura ou tablatura a partir de um arquivo MIDI usando o MuseScore 4.

    Args:
        midi_path: Caminho para o arquivo .mid
        output_dir: Diretório onde os arquivos gerados serão salvos
        output_stem: Nome base dos arquivos de saída (padrão: stem do MIDI)
        formats: Formatos a gerar — subconjunto de ['pdf', 'png', 'musicxml'].
                 Padrão: todos os três.
        musescore_bin: Caminho para o binário do MuseScore. Padrão: detecta no PATH.
        mode: 'score' (partitura padrão) ou 'tab' (tablatura de violão)

    Returns:
        dict com chaves por formato gerado:
          {
            'pdf':      '/caminho/para/arquivo.pdf',
            'png':      ['/caminho/pagina-1.png', ...],
            'musicxml': '/caminho/para/arquivo.musicxml',
          }
    """
    if mode == "tab":
        from modules.tablature.guitar_tab import generate_tab
        tab_formats = [f for f in (formats or ["pdf", "png"]) if f in ("pdf", "png")]
        return generate_tab(
            midi_path=midi_path,
            output_dir=output_dir,
            output_stem=output_stem,
            formats=tab_formats,
            musescore_bin=musescore_bin,
        )

    midi_path  = Path(midi_path)
    output_dir = Path(output_dir)

    if not midi_path.exists():
        raise FileNotFoundError(f"MIDI não encontrado: {midi_path}")

    output_dir.mkdir(parents=True, exist_ok=True)

    stem    = output_stem if output_stem else midi_path.stem
    formats = formats or ["pdf", "png", "musicxml"]
    binary  = musescore_bin or _find_musescore()

    logger.info(f"Gerando tablatura: {midi_path.name}  →  {', '.join(formats)}")
    logger.debug(f"MuseScore: {binary}")

    result = {}

    # ── PDF ──────────────────────────────────────────────────────────────────
    if "pdf" in formats:
        pdf_path = output_dir / f"{stem}.pdf"
        logger.info(f"Gerando PDF...")
        _run_musescore(binary, midi_path, pdf_path)
        result["pdf"] = str(pdf_path)
        logger.info(f"PDF salvo: {pdf_path}")

    # ── PNG ──────────────────────────────────────────────────────────────────
    if "png" in formats:
        png_base = output_dir / f"{stem}.png"
        logger.info(f"Gerando PNG(s)...")
        _run_musescore(binary, midi_path, png_base)

        # MuseScore nomeia as páginas como stem-1.png, stem-2.png, ...
        png_files = sorted(output_dir.glob(f"{stem}-*.png"))

        # Fallback: às vezes gera stem.png sem sufixo quando há só uma página
        if not png_files and (output_dir / f"{stem}.png").exists():
            png_files = [output_dir / f"{stem}.png"]

        result["png"] = [str(p) for p in png_files]
        logger.info(f"{len(png_files)} página(s) PNG salvas em {output_dir}")

    # ── MusicXML ─────────────────────────────────────────────────────────────
    if "musicxml" in formats:
        xml_path = output_dir / f"{stem}.musicxml"
        logger.info(f"Gerando MusicXML...")
        _run_musescore(binary, midi_path, xml_path)
        result["musicxml"] = str(xml_path)
        logger.info(f"MusicXML salvo: {xml_path}")

    return result
