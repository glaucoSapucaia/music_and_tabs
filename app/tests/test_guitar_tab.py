"""
Testes para modules/tablature/guitar_tab.py

Cobertura:
  - _patch_mscx: troca StaffType, corrige StringData, preserva outros nós
  - _patch_mscz: lê ZIP, patcha .mscx interno, salva ZIP válido
  - generate_tab: erros esperados (MuseScore ausente), caminhos de saída
"""

import io
import zipfile
from pathlib import Path
from unittest.mock import MagicMock, patch
from xml.etree import ElementTree as ET

import pytest


# ── Helpers ───────────────────────────────────────────────────────────────────

def _mscx_com_staff_type(group: str, name: str) -> str:
    """Gera um .mscx mínimo com um StaffType específico."""
    return f"""<?xml version="1.0" encoding="UTF-8"?>
<museScore version="4.20">
  <Score>
    <Staff id="1">
      <StaffType group="{group}">
        <name>{name}</name>
      </StaffType>
    </Staff>
    <Part>
      <Instrument>
        <StringData>
          <frets>19</frets>
          <string>52</string>
          <string>57</string>
        </StringData>
      </Instrument>
    </Part>
  </Score>
</museScore>"""


def _make_mscz_from_mscx(tmp_path: Path, mscx_content: str,
                           filename: str = "test.mscz") -> Path:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("score.mscx", mscx_content)
    path = tmp_path / filename
    path.write_bytes(buf.getvalue())
    return path


# ── Testes de _patch_mscx ─────────────────────────────────────────────────────

class TestPatchMscx:
    def test_troca_staff_type_pitched_para_tablatura(self):
        from modules.tablature.guitar_tab import _patch_mscx

        mscx = _mscx_com_staff_type("pitched", "stdNormal")
        result = _patch_mscx(mscx)

        root = ET.fromstring(result.split("\n", 1)[1])  # remove xml declaration
        staff = root.find(".//Staff")
        st = staff.find("StaffType")
        assert st is not None
        assert st.get("group") == "tablature"
        assert st.find("name").text == "tab6StrCommon"

    def test_troca_staff_type_stdperc(self):
        from modules.tablature.guitar_tab import _patch_mscx

        mscx = _mscx_com_staff_type("pitched", "stdPerc")
        result = _patch_mscx(mscx)

        root = ET.fromstring(result.split("\n", 1)[1])
        st = root.find(".//StaffType")
        assert st.get("group") == "tablature"

    def test_nao_toca_staff_type_ja_tablatura(self):
        from modules.tablature.guitar_tab import _patch_mscx

        mscx = _mscx_com_staff_type("tablature", "tab6StrCommon")
        result = _patch_mscx(mscx)

        root = ET.fromstring(result.split("\n", 1)[1])
        st = root.find(".//StaffType")
        # Deve continuar como tablatura
        assert st.get("group") == "tablature"

    def test_corrige_string_data_para_6_cordas(self):
        from modules.tablature.guitar_tab import _patch_mscx, STANDARD_TUNING_MIDI

        mscx = _mscx_com_staff_type("pitched", "stdNormal")
        result = _patch_mscx(mscx)

        root = ET.fromstring(result.split("\n", 1)[1])
        strings = root.findall(".//StringData/string")
        assert len(strings) == 6
        midi_nums = [int(s.text) for s in strings]
        assert midi_nums == STANDARD_TUNING_MIDI

    def test_string_data_tem_19_trastes(self):
        from modules.tablature.guitar_tab import _patch_mscx

        mscx = _mscx_com_staff_type("pitched", "stdNormal")
        result = _patch_mscx(mscx)

        root = ET.fromstring(result.split("\n", 1)[1])
        frets = root.find(".//StringData/frets")
        assert frets is not None
        assert frets.text == "19"

    def test_preserva_estrutura_do_xml(self):
        from modules.tablature.guitar_tab import _patch_mscx

        mscx = _mscx_com_staff_type("pitched", "stdNormal")
        result = _patch_mscx(mscx)

        # Deve ser XML válido
        root = ET.fromstring(result.split("\n", 1)[1])
        assert root.tag == "museScore"
        assert root.find(".//Score") is not None

    def test_retorna_string_com_xml_declaration(self):
        from modules.tablature.guitar_tab import _patch_mscx

        mscx = _mscx_com_staff_type("pitched", "stdNormal")
        result = _patch_mscx(mscx)

        assert result.startswith('<?xml version="1.0" encoding="UTF-8"?>')

    def test_multiplos_instruments_sao_todos_patchados(self):
        from modules.tablature.guitar_tab import _patch_mscx

        mscx = """<?xml version="1.0" encoding="UTF-8"?>
<museScore version="4.20">
  <Score>
    <Staff id="1">
      <StaffType group="pitched"><name>stdNormal</name></StaffType>
    </Staff>
    <Staff id="2">
      <StaffType group="pitched"><name>stdNormal</name></StaffType>
    </Staff>
    <Part>
      <Instrument>
        <StringData><frets>12</frets><string>40</string></StringData>
      </Instrument>
      <Instrument>
        <StringData><frets>12</frets><string>45</string></StringData>
      </Instrument>
    </Part>
  </Score>
</museScore>"""
        result = _patch_mscx(mscx)
        root = ET.fromstring(result.split("\n", 1)[1])

        staff_types = root.findall(".//StaffType")
        assert all(st.get("group") == "tablature" for st in staff_types)

        string_datas = root.findall(".//StringData")
        assert all(len(sd.findall("string")) == 6 for sd in string_datas)


# ── Testes de _patch_mscz ─────────────────────────────────────────────────────

class TestPatchMscz:
    def test_cria_arquivo_mscz_valido(self, tmp_path):
        from modules.tablature.guitar_tab import _patch_mscz

        mscx = _mscx_com_staff_type("pitched", "stdNormal")
        mscz_in = _make_mscz_from_mscx(tmp_path, mscx, "in.mscz")
        mscz_out = tmp_path / "out.mscz"

        _patch_mscz(mscz_in, mscz_out)

        assert mscz_out.exists()
        assert mscz_out.stat().st_size > 0

    def test_output_e_zip_valido(self, tmp_path):
        from modules.tablature.guitar_tab import _patch_mscz

        mscx = _mscx_com_staff_type("pitched", "stdNormal")
        mscz_in = _make_mscz_from_mscx(tmp_path, mscx)
        mscz_out = tmp_path / "out.mscz"

        _patch_mscz(mscz_in, mscz_out)

        assert zipfile.is_zipfile(mscz_out)

    def test_mscx_interno_foi_patchado(self, tmp_path):
        from modules.tablature.guitar_tab import _patch_mscz

        mscx = _mscx_com_staff_type("pitched", "stdNormal")
        mscz_in = _make_mscz_from_mscx(tmp_path, mscx)
        mscz_out = tmp_path / "out.mscz"

        _patch_mscz(mscz_in, mscz_out)

        with zipfile.ZipFile(mscz_out) as zf:
            names = zf.namelist()
            mscx_names = [n for n in names if n.endswith(".mscx")]
            assert mscx_names, "Nenhum .mscx encontrado no ZIP de saída"

            content = zf.read(mscx_names[0]).decode("utf-8")
            root = ET.fromstring(content.split("\n", 1)[1])
            st = root.find(".//StaffType")
            assert st.get("group") == "tablature"

    def test_arquivos_nao_mscx_sao_preservados(self, tmp_path):
        from modules.tablature.guitar_tab import _patch_mscz

        mscx = _mscx_com_staff_type("pitched", "stdNormal")
        # Adicionar arquivo extra no ZIP
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w") as zf:
            zf.writestr("score.mscx", mscx)
            zf.writestr("thumbnail.png", b"\x89PNG\r\n\x1a\n" + b"\x00" * 20)
        mscz_in = tmp_path / "in.mscz"
        mscz_in.write_bytes(buf.getvalue())
        mscz_out = tmp_path / "out.mscz"

        _patch_mscz(mscz_in, mscz_out)

        with zipfile.ZipFile(mscz_out) as zf:
            names = zf.namelist()
        assert "thumbnail.png" in names

    def test_mscz_fixture(self, mscz_file, tmp_path):
        """Usa a fixture sintética do conftest."""
        from modules.tablature.guitar_tab import _patch_mscz

        mscz_out = tmp_path / "out.mscz"
        _patch_mscz(mscz_file, mscz_out)

        assert zipfile.is_zipfile(mscz_out)
        with zipfile.ZipFile(mscz_out) as zf:
            mscx_names = [n for n in zf.namelist() if n.endswith(".mscx")]
            content = zf.read(mscx_names[0]).decode("utf-8")
        root = ET.fromstring(content.split("\n", 1)[1])
        st = root.find(".//StaffType")
        assert st.get("group") == "tablature"


# ── Testes de generate_tab ────────────────────────────────────────────────────

class TestGenerateTab:
    def test_levanta_se_musescore_nao_encontrado(self, tmp_path, midi_file):
        from modules.tablature.guitar_tab import generate_tab

        with patch("shutil.which", return_value=None):
            with pytest.raises(RuntimeError, match="MuseScore"):
                generate_tab(
                    midi_path=midi_file,
                    output_dir=tmp_path,
                    musescore_bin=None,
                )

    def test_levanta_se_midi_nao_existe(self, tmp_path):
        from modules.tablature.guitar_tab import generate_tab

        with pytest.raises(Exception):
            generate_tab(
                midi_path=tmp_path / "nao_existe.mid",
                output_dir=tmp_path,
                musescore_bin="musescore4",
            )

    def test_stem_padrao_usa_nome_do_midi(self, tmp_path, midi_file):
        """O stem padrão deve derivar do nome do arquivo MIDI."""
        from modules.tablature.guitar_tab import generate_tab

        # Renomear fixture para ter nome previsível
        named_midi = tmp_path / "minha_musica.mid"
        named_midi.write_bytes(midi_file.read_bytes())

        def mock_run(cmd, **kwargs):
            # O path de saída está sempre após "-o", não em cmd[2]
            # (quando há "-r dpi", cmd[2] é o valor do DPI, não o path)
            out_path = Path(cmd[cmd.index("-o") + 1])
            out_path.parent.mkdir(parents=True, exist_ok=True)
            if str(out_path).endswith(".mscz"):
                buf = io.BytesIO()
                with zipfile.ZipFile(buf, "w") as zf:
                    zf.writestr("score.mscx",
                        '<?xml version="1.0"?><museScore><Score>'
                        '<Staff id="1"><StaffType group="pitched">'
                        '<name>stdNormal</name></StaffType></Staff>'
                        '<Part><Instrument><StringData>'
                        '<frets>19</frets></StringData></Instrument>'
                        '</Part></Score></museScore>')
                out_path.write_bytes(buf.getvalue())
            else:
                out_path.write_bytes(b"\x00" * 10)
            result = MagicMock()
            result.returncode = 0
            return result

        with patch("subprocess.run", side_effect=mock_run):
            result = generate_tab(
                midi_path=named_midi,
                output_dir=tmp_path,
                formats=[],  # sem PDF/PNG para simplificar
                musescore_bin="mscore4",
            )

        # O mscz gerado deve ter o stem do MIDI
        assert "minha_musica_tab" in result.get("mscz_tab", "")

    def test_cria_diretorio_de_saida(self, tmp_path, midi_file):
        from modules.tablature.guitar_tab import generate_tab

        output_dir = tmp_path / "novo_dir"

        def mock_run(cmd, **kwargs):
            out_path = Path(cmd[cmd.index("-o") + 1])
            out_path.parent.mkdir(parents=True, exist_ok=True)
            if str(out_path).endswith(".mscz"):
                buf = io.BytesIO()
                with zipfile.ZipFile(buf, "w") as zf:
                    zf.writestr("score.mscx",
                        '<?xml version="1.0"?><museScore><Score>'
                        '<Staff id="1"><StaffType group="pitched">'
                        '<name>stdNormal</name></StaffType></Staff>'
                        '<Part><Instrument><StringData>'
                        '<frets>19</frets></StringData></Instrument>'
                        '</Part></Score></museScore>')
                out_path.write_bytes(buf.getvalue())
            else:
                out_path.write_bytes(b"\x00" * 10)
            result = MagicMock()
            result.returncode = 0
            return result

        with patch("subprocess.run", side_effect=mock_run):
            generate_tab(
                midi_path=midi_file,
                output_dir=output_dir,
                formats=[],
                musescore_bin="mscore4",
            )

        assert output_dir.exists()
