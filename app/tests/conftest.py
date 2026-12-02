"""
Fixtures compartilhadas entre todos os testes do projeto.

Estratégia:
  - Arquivos reais (MIDI, PNG, MP4) ficam em tests/fixtures/ e são usados
    nos testes de integração.
  - Dados sintéticos são gerados em memória para testes unitários rápidos.
  - tmp_path (fixture nativa do pytest) isola arquivos temporários por teste.
"""

import io
import struct
import zipfile
from pathlib import Path

import pytest


# ── Caminhos para fixtures reais ──────────────────────────────────────────────

FIXTURES_DIR = Path(__file__).parent / "fixtures"
REAL_MIDI    = FIXTURES_DIR / "conversa.mid"
REAL_PNG     = FIXTURES_DIR / "conversa_tab_scroll.png"
REAL_MP4     = FIXTURES_DIR / "conversa.mp4"


# ── Helpers para gerar fixtures sintéticas ───────────────────────────────────

def _make_minimal_midi(tmp_path: Path, filename: str = "test.mid") -> Path:
    """
    Gera um arquivo MIDI válido e mínimo com duas notas:
      nota 1: pitch=60 (C4), onset=1.0s, offset=1.5s
      nota 2: pitch=64 (E4), onset=3.0s, offset=3.5s
    Tempo: 500000 µs/beat (120 BPM), time division: 480 ticks/beat.
    """
    ticks_per_beat = 480
    tempo = 500000  # µs/beat → 120 BPM

    def var_len(value: int) -> bytes:
        """Encoda um inteiro em formato MIDI variable-length."""
        result = [value & 0x7F]
        value >>= 7
        while value:
            result.append((value & 0x7F) | 0x80)
            value >>= 7
        return bytes(reversed(result))

    def ticks(seconds: float) -> int:
        beats = seconds / (tempo / 1_000_000)
        return int(beats * ticks_per_beat)

    # Tempo meta-event: Set Tempo
    tempo_event = (
        b"\x00"              # delta time = 0
        b"\xff\x51\x03"      # meta: Set Tempo, 3 bytes
        + struct.pack(">I", tempo)[1:]  # 3 bytes big-endian
    )

    # Duas notas (note on/off)
    def note_events(pitch: int, onset_s: float, offset_s: float) -> bytes:
        on_tick  = ticks(onset_s)
        off_tick = ticks(offset_s)
        dur_tick = off_tick - on_tick
        return (
            var_len(on_tick)  + bytes([0x90, pitch, 100]) +  # Note On
            var_len(dur_tick) + bytes([0x80, pitch, 0])       # Note Off
        )

    track_data = (
        tempo_event
        + note_events(60, 1.0, 1.5)
        + note_events(64, 3.0, 3.5)
        + b"\x00\xff\x2f\x00"  # End of Track
    )

    track_chunk = b"MTrk" + struct.pack(">I", len(track_data)) + track_data
    header      = b"MThd" + struct.pack(">I", 6) + struct.pack(">HHH", 1, 1, ticks_per_beat)

    path = tmp_path / filename
    path.write_bytes(header + track_chunk)
    return path


def _make_minimal_png(tmp_path: Path, width: int = 400, height: int = 60,
                      filename: str = "scroll.png") -> Path:
    """
    Gera um PNG sintético simulando um scroll de tablatura realista:
      - fundo branco
      - bloco denso de letras "TAB" em x=10..17 (colunas inteiras escuras,
        como as letras empilhadas de um cabeçalho de tablatura)
      - notas musicais FINAS em x=48..55 e x=348..355 (apenas ~6px de altura,
        no meio da pauta — densidade vertical baixa)
    Usa apenas stdlib — sem Pillow/numpy.
    """
    import zlib

    TAB_X      = range(10, 18)    # bloco denso (letras TAB)
    NOTE_XS    = (range(48, 56), range(348, 356))   # notas finas
    NOTE_ROWS  = range(28, 34)    # 6px de altura no meio da pauta

    rows = []
    for y in range(height):
        row = []
        for x in range(width):
            if x in TAB_X:
                row.extend([10, 10, 10])          # letra TAB: coluna densa
            elif any(x in rng for rng in NOTE_XS) and y in NOTE_ROWS:
                row.extend([10, 10, 10])          # nota: poucos px escuros
            else:
                row.extend([255, 255, 255])       # branco
        # PNG row: filtro 0 (None) + pixels RGB
        rows.append(b"\x00" + bytes(row))

    raw = b"".join(rows)
    compressed = zlib.compress(raw)

    def chunk(name: bytes, data: bytes) -> bytes:
        import binascii
        c = name + data
        return struct.pack(">I", len(data)) + c + struct.pack(">I", binascii.crc32(c) & 0xFFFFFFFF)

    ihdr_data = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    png = (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", ihdr_data)
        + chunk(b"IDAT", compressed)
        + chunk(b"IEND", b"")
    )

    path = tmp_path / filename
    path.write_bytes(png)
    return path


def _make_minimal_mscx() -> str:
    """Retorna um .mscx mínimo com StaffType stdNormal e StringData de 4 cordas."""
    return """<?xml version="1.0" encoding="UTF-8"?>
<museScore version="4.20">
  <Score>
    <Staff id="1">
      <StaffType group="pitched">
        <name>stdNormal</name>
      </StaffType>
    </Staff>
    <Part>
      <Instrument>
        <StringData>
          <frets>19</frets>
          <string>52</string>
          <string>57</string>
          <string>62</string>
          <string>67</string>
        </StringData>
      </Instrument>
    </Part>
  </Score>
</museScore>"""


def _make_minimal_mscz(tmp_path: Path, filename: str = "test.mscz") -> Path:
    """Empacota um .mscx mínimo em um .mscz (ZIP)."""
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("test.mscx", _make_minimal_mscx())
    path = tmp_path / filename
    path.write_bytes(buf.getvalue())
    return path


# ── Fixtures pytest ───────────────────────────────────────────────────────────

@pytest.fixture
def midi_file(tmp_path):
    """MIDI sintético com 2 notas, 120 BPM."""
    return _make_minimal_midi(tmp_path)


@pytest.fixture
def scroll_png(tmp_path):
    """PNG sintético simulando scroll de tablatura (400×60px, notas em x≈50 e x≈350)."""
    return _make_minimal_png(tmp_path)


@pytest.fixture
def mscz_file(tmp_path):
    """Arquivo .mscz mínimo com StaffType pitched e StringData de 4 cordas."""
    return _make_minimal_mscz(tmp_path)


@pytest.fixture
def real_midi():
    """MIDI real do projeto — pulado se ausente."""
    pytest.importorskip("pretty_midi")  # garante que a lib está disponível
    if not REAL_MIDI.exists():
        pytest.skip(f"Fixture real não encontrada: {REAL_MIDI}")
    return REAL_MIDI


@pytest.fixture
def real_png():
    """PNG de scroll real do projeto — pulado se ausente."""
    if not REAL_PNG.exists():
        pytest.skip(f"Fixture real não encontrada: {REAL_PNG}")
    return REAL_PNG


@pytest.fixture
def real_mp4():
    """MP4 real do projeto — pulado se ausente."""
    if not REAL_MP4.exists():
        pytest.skip(f"Fixture real não encontrada: {REAL_MP4}")
    return REAL_MP4
