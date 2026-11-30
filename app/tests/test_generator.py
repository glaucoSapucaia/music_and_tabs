"""
Testes para modules/tablature/generator.py

Cobertura:
  - _find_musescore: detecta binário no PATH, levanta se ausente
  - generate: delega para guitar_tab quando mode='tab', gera formatos corretos,
              erros esperados (MIDI não encontrado, MuseScore ausente)
"""

import shutil
from pathlib import Path
from unittest.mock import MagicMock, call, patch

import pytest


# ── Testes de _find_musescore ─────────────────────────────────────────────────

class TestFindMusescore:
    def test_retorna_caminho_quando_encontrado(self):
        from modules.tablature.generator import _find_musescore

        with patch("shutil.which", side_effect=lambda name: (
            "/usr/bin/mscore4" if name == "mscore4" else None
        )):
            path = _find_musescore()
        assert path == "/usr/bin/mscore4"

    def test_tenta_candidatos_em_ordem(self):
        from modules.tablature.generator import _find_musescore, _MUSESCORE_CANDIDATES

        chamadas = []

        def mock_which(name):
            chamadas.append(name)
            # Só encontra o terceiro candidato
            return "/usr/bin/mscore" if name == "mscore" else None

        with patch("shutil.which", side_effect=mock_which):
            path = _find_musescore()

        assert path == "/usr/bin/mscore"
        assert chamadas == _MUSESCORE_CANDIDATES

    def test_levanta_se_nenhum_candidato_encontrado(self):
        from modules.tablature.generator import _find_musescore

        with patch("shutil.which", return_value=None):
            with pytest.raises(RuntimeError, match="MuseScore"):
                _find_musescore()

    def test_mensagem_de_erro_inclui_instrucao_de_instalacao(self):
        from modules.tablature.generator import _find_musescore

        with patch("shutil.which", return_value=None):
            with pytest.raises(RuntimeError) as exc_info:
                _find_musescore()
        assert "install_musescore" in str(exc_info.value)


# ── Testes de generate ────────────────────────────────────────────────────────

class TestGenerate:
    def _mock_run_ok(self, output_files: dict):
        """Retorna um side_effect que cria os arquivos esperados."""
        def run(cmd, **kwargs):
            out_path = Path(cmd[2])
            out_path.parent.mkdir(parents=True, exist_ok=True)
            if str(out_path) in output_files:
                out_path.write_bytes(output_files[str(out_path)])
            else:
                out_path.write_bytes(b"\x00" * 10)
            result = MagicMock()
            result.returncode = 0
            result.stdout = ""
            result.stderr = ""
            return result
        return run

    def test_levanta_se_midi_nao_existe(self, tmp_path):
        from modules.tablature.generator import generate

        with pytest.raises(FileNotFoundError, match="MIDI"):
            generate(
                midi_path=tmp_path / "nao_existe.mid",
                output_dir=tmp_path,
                musescore_bin="mscore4",
            )

    def test_levanta_se_musescore_nao_encontrado(self, tmp_path, midi_file):
        from modules.tablature.generator import generate

        with patch("shutil.which", return_value=None):
            with pytest.raises(RuntimeError, match="MuseScore"):
                generate(
                    midi_path=midi_file,
                    output_dir=tmp_path,
                )

    def test_gera_pdf(self, tmp_path, midi_file):
        from modules.tablature.generator import generate

        pdf_path = tmp_path / "test.pdf"

        with patch("subprocess.run", side_effect=self._mock_run_ok({str(pdf_path): b"%PDF"})):
            result = generate(
                midi_path=midi_file,
                output_dir=tmp_path,
                formats=["pdf"],
                musescore_bin="mscore4",
            )

        assert "pdf" in result
        assert result["pdf"] == str(pdf_path)

    def test_gera_png_lista(self, tmp_path, midi_file):
        from modules.tablature.generator import generate

        # MuseScore cria stem-1.png, stem-2.png
        (tmp_path / "test-1.png").write_bytes(b"\x89PNG")
        (tmp_path / "test-2.png").write_bytes(b"\x89PNG")

        def mock_run(cmd, **kwargs):
            result = MagicMock()
            result.returncode = 0
            result.stdout = result.stderr = ""
            return result

        with patch("subprocess.run", side_effect=mock_run):
            result = generate(
                midi_path=midi_file,
                output_dir=tmp_path,
                formats=["png"],
                musescore_bin="mscore4",
            )

        assert "png" in result
        assert len(result["png"]) == 2
        assert all(p.endswith(".png") for p in result["png"])

    def test_png_fallback_sem_sufixo(self, tmp_path, midi_file):
        """Quando há só uma página, MuseScore pode gerar stem.png sem sufixo."""
        from modules.tablature.generator import generate

        (tmp_path / "test.png").write_bytes(b"\x89PNG")

        def mock_run(cmd, **kwargs):
            result = MagicMock()
            result.returncode = 0
            result.stdout = result.stderr = ""
            return result

        with patch("subprocess.run", side_effect=mock_run):
            result = generate(
                midi_path=midi_file,
                output_dir=tmp_path,
                formats=["png"],
                musescore_bin="mscore4",
            )

        assert len(result["png"]) == 1

    def test_gera_musicxml(self, tmp_path, midi_file):
        from modules.tablature.generator import generate

        xml_path = tmp_path / "test.musicxml"

        with patch("subprocess.run", side_effect=self._mock_run_ok({str(xml_path): b"<score"})):
            result = generate(
                midi_path=midi_file,
                output_dir=tmp_path,
                formats=["musicxml"],
                musescore_bin="mscore4",
            )

        assert "musicxml" in result

    def test_stem_customizado(self, tmp_path, midi_file):
        from modules.tablature.generator import generate

        def mock_run(cmd, **kwargs):
            out_path = Path(cmd[2])
            out_path.write_bytes(b"\x00")
            result = MagicMock()
            result.returncode = 0
            result.stdout = result.stderr = ""
            return result

        with patch("subprocess.run", side_effect=mock_run):
            result = generate(
                midi_path=midi_file,
                output_dir=tmp_path,
                output_stem="minha_musica",
                formats=["pdf"],
                musescore_bin="mscore4",
            )

        assert "minha_musica.pdf" in result["pdf"]

    def test_formatos_padrao_sao_todos(self, tmp_path, midi_file):
        """Sem especificar formats, deve gerar pdf, png e musicxml."""
        from modules.tablature.generator import generate

        chamadas_musescore = []

        def mock_run(cmd, **kwargs):
            out_path = Path(cmd[2])
            out_path.write_bytes(b"\x00")
            chamadas_musescore.append(out_path.suffix)
            result = MagicMock()
            result.returncode = 0
            result.stdout = result.stderr = ""
            return result

        with patch("subprocess.run", side_effect=mock_run):
            result = generate(
                midi_path=midi_file,
                output_dir=tmp_path,
                musescore_bin="mscore4",
            )

        assert "pdf" in result
        assert "png" in result
        assert "musicxml" in result

    def test_mode_tab_delega_para_guitar_tab(self, tmp_path, midi_file):
        from modules.tablature.generator import generate

        with patch("modules.tablature.guitar_tab.generate_tab") as mock_gen_tab:
            mock_gen_tab.return_value = {"mscz_tab": str(tmp_path / "x.mscz")}
            generate(
                midi_path=midi_file,
                output_dir=tmp_path,
                formats=["pdf", "png"],
                musescore_bin="mscore4",
                mode="tab",
            )
        mock_gen_tab.assert_called_once()

    def test_cria_diretorio_de_saida(self, tmp_path, midi_file):
        from modules.tablature.generator import generate

        novo_dir = tmp_path / "saida"

        def mock_run(cmd, **kwargs):
            out_path = Path(cmd[2])
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_bytes(b"\x00")
            result = MagicMock()
            result.returncode = 0
            result.stdout = result.stderr = ""
            return result

        with patch("subprocess.run", side_effect=mock_run):
            generate(
                midi_path=midi_file,
                output_dir=novo_dir,
                formats=["pdf"],
                musescore_bin="mscore4",
            )

        assert novo_dir.exists()
