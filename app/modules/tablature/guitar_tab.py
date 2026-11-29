"""
Módulo de geração de tablatura de violão.

Fluxo:
  1. MIDI → .mscz via MuseScore (já reconhece como guitarra)
  2. Abre o .mscz (que é um ZIP com score.mscx dentro)
  3. Patcha o .mscx: troca StaffType de pitched→tablature e corrige StringData
  4. Salva o .mscz patchado
  5. .mscz patchado → PDF + PNG via MuseScore

O MuseScore já calcula o voicing (string/fret) automaticamente quando o StaffType
é tablatura e o instrumento tem StringData correto.
"""

import shutil
import subprocess
import zipfile
from io import BytesIO
from pathlib import Path
from xml.etree import ElementTree as ET

from loguru import logger


# Afinação padrão do violão em MIDI numbers (E2=40, A2=45, D3=50, G3=55, B3=59, E4=64)
STANDARD_TUNING_MIDI = [40, 45, 50, 55, 59, 64]

# StaffType de tablatura (extraído do template 03-Guitar_Tablature do MuseScore)
STAFF_TYPE_TAB_XML = """<StaffType group="tablature">
          <name>tab6StrCommon</name>
          <lines>6</lines>
          <lineDistance>1.5</lineDistance>
          <timesig>0</timesig>
          <durations>0</durations>
          <durationFontName>MuseScore Tab Modern</durationFontName>
          <durationFontSize>15</durationFontSize>
          <durationFontY>0</durationFontY>
          <fretUseTextStyle>1</fretUseTextStyle>
          <fretTextStyle>tab_fret_number</fretTextStyle>
          <linesThrough>0</linesThrough>
          <minimStyle>1</minimStyle>
          <onLines>1</onLines>
          <showRests>0</showRests>
          <stemsDown>1</stemsDown>
          <stemsThrough>0</stemsThrough>
          <upsideDown>0</upsideDown>
          <useNumbers>1</useNumbers>
          </StaffType>"""


def _patch_mscx(mscx_content: str) -> str:
    """
    Patcha o conteúdo do .mscx para:
    1. Trocar StaffType de pitched (stdNormal) para tablatura (tab6StrCommon)
    2. Corrigir StringData para as 6 cordas padrão do violão
    """
    root = ET.fromstring(mscx_content)

    patched_staff = 0
    patched_strings = 0

    for staff in root.iter("Staff"):
        staff_type = staff.find("StaffType")
        if staff_type is not None:
            group = staff_type.get("group", "")
            name_el = staff_type.find("name")
            name = name_el.text if name_el is not None else ""
            if group == "pitched" or name in ("stdNormal", "stdPerc"):
                # Substitui o StaffType inteiro
                staff.remove(staff_type)
                new_st = ET.fromstring(STAFF_TYPE_TAB_XML)
                # Insere no mesmo índice
                staff.insert(0, new_st)
                patched_staff += 1

    for instrument in root.iter("Instrument"):
        string_data = instrument.find("StringData")
        if string_data is not None:
            instrument.remove(string_data)
            new_sd = ET.Element("StringData")
            ET.SubElement(new_sd, "frets").text = "19"
            for midi_num in STANDARD_TUNING_MIDI:
                s = ET.SubElement(new_sd, "string")
                s.text = str(midi_num)
            instrument.append(new_sd)
            patched_strings += 1

    logger.debug(f"StaffType patchado: {patched_staff}  StringData: {patched_strings}")

    ET.indent(root, space="  ")
    return '<?xml version="1.0" encoding="UTF-8"?>\n' + ET.tostring(root, encoding="unicode")


def _patch_mscz(mscz_input: Path, mscz_output: Path) -> None:
    """
    Lê um .mscz, patcha o .mscx interno e salva um novo .mscz.
    """
    buf = BytesIO()
    with zipfile.ZipFile(mscz_input, "r") as zin, \
         zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zout:

        for item in zin.infolist():
            data = zin.read(item.filename)
            if item.filename.endswith(".mscx"):
                mscx_str = data.decode("utf-8")
                mscx_patched = _patch_mscx(mscx_str)
                data = mscx_patched.encode("utf-8")
                logger.debug(f"Patchado: {item.filename}")
            zout.writestr(item, data)

    mscz_output.write_bytes(buf.getvalue())


def generate_scroll_png(
    mscz_path: str | Path,
    output_path: str | Path,
    dpi: int = 96,
    style_path: str | Path | None = None,
    musescore_bin: str | None = None,
) -> Path:
    """
    Exporta o .mscz como um PNG de rolo (linha única longa).

    Usa um estilo de página extremamente larga para forçar todos os
    compassos em uma única linha horizontal.

    Args:
        mscz_path: Arquivo .mscz da tablatura patchada
        output_path: Caminho do PNG de saída
        dpi: Resolução (padrão 96 — equilíbrio entre qualidade e tamanho)
        style_path: Estilo .mss de rolo (padrão: config/tab_scroll_style.mss)
        musescore_bin: Binário do MuseScore

    Returns:
        Path do PNG gerado
    """
    mscz_path   = Path(mscz_path)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    if style_path is None:
        style_path = Path(__file__).parent.parent.parent / "config" / "tab_scroll_style.mss"

    binary = musescore_bin or shutil.which("mscore4") or shutil.which("musescore4") or shutil.which("mscore")
    if not binary:
        raise RuntimeError("MuseScore não encontrado.")

    logger.info(f"Gerando PNG de rolo: {mscz_path.name}")

    result = subprocess.run(
        [binary, "-S", str(style_path), "-r", str(dpi), "-o", str(output_path), str(mscz_path)],
        capture_output=True, text=True,
    )

    # MuseScore adiciona sufixo -1 quando há apenas uma página
    candidate = output_path.parent / (output_path.stem + "-1" + output_path.suffix)
    if candidate.exists():
        candidate.rename(output_path)

    if not output_path.exists():
        raise RuntimeError(f"MuseScore não gerou o PNG de rolo.\n{result.stdout}")

    # Lê dimensões
    import struct
    with open(output_path, "rb") as f:
        f.read(16)
        w = struct.unpack(">I", f.read(4))[0]
        h = struct.unpack(">I", f.read(4))[0]

    logger.info(f"PNG de rolo: {w}×{h}px  ({w/h:.0f}:1)  →  {output_path}")
    return output_path


def generate_tab(
    midi_path: str | Path,
    output_dir: str | Path,
    output_stem: str | None = None,
    formats: list[str] | None = None,
    musescore_bin: str | None = None,
    dpi: int = 150,
) -> dict:
    """
    Gera tablatura de violão a partir de um MIDI.

    Fluxo:
      MIDI → .mscz (MuseScore) → patch StaffType+StringData → .mscz tab → PDF+PNG (MuseScore)

    O MuseScore calcula o voicing (string/fret) automaticamente ao renderizar
    um score com StaffType=tablatura e StringData correto.

    Args:
        midi_path: Caminho para o arquivo .mid
        output_dir: Diretório de saída
        output_stem: Nome base dos arquivos (padrão: stem do MIDI)
        formats: Formatos a gerar — ['pdf', 'png']. Padrão: ambos.
        musescore_bin: Caminho do binário do MuseScore (detecta no PATH se None)
        dpi: Resolução dos PNGs em DPI (padrão: 150)

    Returns:
        dict com 'pdf', 'png' (lista de páginas), 'mscz_tab'
    """
    midi_path  = Path(midi_path)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    stem      = output_stem if output_stem else midi_path.stem
    formats   = formats or ["pdf", "png"]
    file_stem = stem if stem.endswith("_tab") else f"{stem}_tab"

    binary = musescore_bin or shutil.which("mscore4") or shutil.which("musescore4") or shutil.which("mscore")
    if not binary:
        raise RuntimeError(
            "MuseScore não encontrado. Instale com:\n"
            "  bash app/scripts/install_musescore.sh"
        )

    logger.info(f"Gerando tablatura de violão: {midi_path.name}")

    # ── Passo 1: MIDI → .mscz via MuseScore ──────────────────────────────────
    mscz_raw  = output_dir / f"{file_stem}_raw.mscz"
    logger.info("Passo 1/3: MIDI → .mscz...")
    subprocess.run(
        [binary, "-o", str(mscz_raw), str(midi_path)],
        capture_output=True, text=True,
    )
    if not mscz_raw.exists():
        raise RuntimeError("MuseScore falhou ao converter MIDI para .mscz.")

    # ── Passo 2: Patcha StaffType → tablatura ────────────────────────────────
    mscz_tab = output_dir / f"{file_stem}.mscz"
    logger.info("Passo 2/3: Convertendo para tablatura...")
    _patch_mscz(mscz_raw, mscz_tab)
    mscz_raw.unlink(missing_ok=True)

    result_files = {"mscz_tab": str(mscz_tab)}

    # ── Passo 3: .mscz tab → PDF / PNG via MuseScore ─────────────────────────
    if "pdf" in formats:
        pdf_path = output_dir / f"{file_stem}.pdf"
        logger.info("Passo 3/3: Renderizando PDF...")
        subprocess.run(
            [binary, "-o", str(pdf_path), str(mscz_tab)],
            capture_output=True, text=True,
        )
        if pdf_path.exists():
            result_files["pdf"] = str(pdf_path)
            logger.info(f"PDF salvo: {pdf_path}")
        else:
            logger.warning("PDF não gerado.")

    if "png" in formats:
        png_base = output_dir / f"{file_stem}.png"
        logger.info("Renderizando PNG(s)...")
        subprocess.run(
            [binary, "-r", str(dpi), "-o", str(png_base), str(mscz_tab)],
            capture_output=True, text=True,
        )
        png_files = sorted(output_dir.glob(f"{file_stem}-*.png"))
        if not png_files and (output_dir / f"{file_stem}.png").exists():
            png_files = [output_dir / f"{file_stem}.png"]

        result_files["png"] = [str(p) for p in png_files]
        logger.info(f"{len(png_files)} página(s) PNG salvas")

    return result_files
