"""
Testes para modules/audio_processing/transcription.py (Basic Pitch)

Cobertura:
  - transcribe: erros esperados, estrutura do retorno, escrita de arquivos
  - Integração com mock do basic_pitch.inference.predict
"""

import json
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest


# ── Fixtures locais ───────────────────────────────────────────────────────────

def _make_audio_file(tmp_path: Path, suffix: str = ".wav") -> Path:
    """Cria um arquivo de áudio falso (apenas para existir no disco)."""
    path = tmp_path / f"audio{suffix}"
    path.write_bytes(b"RIFF\x00\x00\x00\x00WAVEfmt ")  # header WAV mínimo
    return path


def _mock_midi_data():
    """Retorna um mock de pretty_midi.PrettyMIDI que implementa .write()."""
    midi = MagicMock()
    midi.write = MagicMock()
    return midi


def _mock_note_events():
    """Retorna uma lista de note_events no formato do Basic Pitch."""
    return [
        (1.0, 1.5, 60, 0.9, None),   # start, end, pitch, amplitude, pitch_bends
        (2.0, 2.5, 64, 0.8, [0.0, 0.1]),
        (3.0, 3.5, 67, 0.7, None),
    ]


# ── Testes ────────────────────────────────────────────────────────────────────

class TestTranscribe:
    def _run_transcribe(self, audio_path, tmp_path, **kwargs):
        from modules.audio_processing.transcription import transcribe

        midi_dir  = tmp_path / "midi"
        notes_dir = tmp_path / "notes"

        with patch("modules.audio_processing.transcription.predict") as mock_predict:
            mock_predict.return_value = (
                MagicMock(),           # model_output (não usado diretamente)
                _mock_midi_data(),     # midi_data
                _mock_note_events(),   # note_events
            )
            result = transcribe(
                audio_path=audio_path,
                output_midi_dir=midi_dir,
                output_notes_dir=notes_dir,
                **kwargs,
            )
        return result, midi_dir, notes_dir

    def test_levanta_se_audio_nao_existe(self, tmp_path):
        from modules.audio_processing.transcription import transcribe

        with pytest.raises(FileNotFoundError, match="não encontrado"):
            transcribe(
                audio_path=tmp_path / "nao_existe.wav",
                output_midi_dir=tmp_path / "midi",
                output_notes_dir=tmp_path / "notes",
            )

    def test_retorno_tem_chaves_corretas(self, tmp_path):
        audio = _make_audio_file(tmp_path)
        result, _, _ = self._run_transcribe(audio, tmp_path)

        assert "midi_path" in result
        assert "notes_path" in result
        assert "note_count" in result

    def test_note_count_correto(self, tmp_path):
        audio = _make_audio_file(tmp_path)
        result, _, _ = self._run_transcribe(audio, tmp_path)

        assert result["note_count"] == 3  # _mock_note_events tem 3 notas

    def test_midi_path_tem_extensao_mid(self, tmp_path):
        audio = _make_audio_file(tmp_path)
        result, _, _ = self._run_transcribe(audio, tmp_path)

        assert result["midi_path"].endswith(".mid")

    def test_notes_path_tem_extensao_json(self, tmp_path):
        audio = _make_audio_file(tmp_path)
        result, _, _ = self._run_transcribe(audio, tmp_path)

        assert result["notes_path"].endswith(".json")

    def test_stem_padrao_usa_nome_do_audio(self, tmp_path):
        audio = tmp_path / "minha_musica.wav"
        audio.write_bytes(b"RIFF")
        result, _, _ = self._run_transcribe(audio, tmp_path)

        assert "minha_musica" in result["midi_path"]

    def test_stem_customizado(self, tmp_path):
        audio = _make_audio_file(tmp_path)
        result, _, _ = self._run_transcribe(audio, tmp_path, output_stem="versao_2")

        assert "versao_2" in result["midi_path"]
        assert "versao_2" in result["notes_path"]

    def test_escreve_midi(self, tmp_path):
        """midi_data.write() deve ser chamado com o caminho correto."""
        from modules.audio_processing.transcription import transcribe

        audio    = _make_audio_file(tmp_path)
        midi_dir = tmp_path / "midi"

        midi_mock = _mock_midi_data()
        with patch("modules.audio_processing.transcription.predict",
                   return_value=(MagicMock(), midi_mock, _mock_note_events())):
            transcribe(
                audio_path=audio,
                output_midi_dir=midi_dir,
                output_notes_dir=tmp_path / "notes",
            )

        midi_mock.write.assert_called_once()
        called_path = midi_mock.write.call_args[0][0]
        assert called_path.endswith(".mid")

    def test_json_de_notas_e_valido(self, tmp_path):
        """O arquivo JSON de notas deve ser válido e ter a estrutura esperada."""
        from modules.audio_processing.transcription import transcribe

        audio    = _make_audio_file(tmp_path)
        midi_dir  = tmp_path / "midi"
        notes_dir = tmp_path / "notes"

        with patch("modules.audio_processing.transcription.predict",
                   return_value=(MagicMock(), _mock_midi_data(), _mock_note_events())):
            result = transcribe(
                audio_path=audio,
                output_midi_dir=midi_dir,
                output_notes_dir=notes_dir,
            )

        notes_path = Path(result["notes_path"])
        assert notes_path.exists()

        with open(notes_path) as f:
            data = json.load(f)

        assert "note_count" in data
        assert "notes" in data
        assert "source_file" in data
        assert data["note_count"] == 3
        assert len(data["notes"]) == 3

    def test_nota_tem_campos_corretos(self, tmp_path):
        from modules.audio_processing.transcription import transcribe

        audio = _make_audio_file(tmp_path)

        with patch("modules.audio_processing.transcription.predict",
                   return_value=(MagicMock(), _mock_midi_data(), _mock_note_events())):
            result = transcribe(
                audio_path=audio,
                output_midi_dir=tmp_path / "midi",
                output_notes_dir=tmp_path / "notes",
            )

        with open(result["notes_path"]) as f:
            data = json.load(f)

        nota = data["notes"][0]
        for campo in ["start_time", "end_time", "pitch_midi", "amplitude", "pitch_bends"]:
            assert campo in nota, f"Campo '{campo}' ausente na nota"

    def test_cria_diretorios_de_saida(self, tmp_path):
        audio    = _make_audio_file(tmp_path)
        midi_dir  = tmp_path / "novo" / "midi"
        notes_dir = tmp_path / "novo" / "notes"

        from modules.audio_processing.transcription import transcribe
        with patch("modules.audio_processing.transcription.predict",
                   return_value=(MagicMock(), _mock_midi_data(), _mock_note_events())):
            transcribe(
                audio_path=audio,
                output_midi_dir=midi_dir,
                output_notes_dir=notes_dir,
            )

        assert midi_dir.exists()
        assert notes_dir.exists()

    def test_pitch_bends_none_vira_lista_vazia(self, tmp_path):
        """note[4] == None deve ser serializado como [] no JSON."""
        from modules.audio_processing.transcription import transcribe

        audio = _make_audio_file(tmp_path)
        notes = [(1.0, 1.5, 60, 0.9, None)]  # pitch_bends = None

        with patch("modules.audio_processing.transcription.predict",
                   return_value=(MagicMock(), _mock_midi_data(), notes)):
            result = transcribe(
                audio_path=audio,
                output_midi_dir=tmp_path / "midi",
                output_notes_dir=tmp_path / "notes",
            )

        with open(result["notes_path"]) as f:
            data = json.load(f)

        assert data["notes"][0]["pitch_bends"] == []
