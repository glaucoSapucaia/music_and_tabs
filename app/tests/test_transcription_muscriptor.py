"""
Testes para modules/audio_processing/transcription_muscriptor.py (MuScriptor)

Cobertura:
  - transcribe: erros esperados (arquivo não encontrado, auth HuggingFace),
    estrutura do retorno, escrita do MIDI, parâmetros repassados ao modelo
"""

from pathlib import Path
from unittest.mock import MagicMock, patch, call

import pytest


# ── Helpers ───────────────────────────────────────────────────────────────────

def _make_audio(tmp_path: Path, suffix: str = ".mp3") -> Path:
    path = tmp_path / f"audio{suffix}"
    path.write_bytes(b"\xff\xfb\x90\x00")  # header MP3 mínimo
    return path


def _mock_model(midi_bytes: bytes = b"MThd\x00\x00\x00\x06"):
    """Retorna um mock do TranscriptionModel."""
    model = MagicMock()
    model.transcribe_to_midi.return_value = midi_bytes
    return model


# ── Testes ────────────────────────────────────────────────────────────────────

class TestTranscribeMuscriptor:
    def _run(self, audio_path, tmp_path, midi_bytes=b"MThd", **kwargs):
        from modules.audio_processing.transcription_muscriptor import transcribe

        output_dir = tmp_path / "midi"
        model = _mock_model(midi_bytes)

        # TranscriptionModel é importado localmente dentro da função (from muscriptor import ...)
        # então o patch deve ser no módulo de origem: muscriptor.TranscriptionModel
        with patch("muscriptor.TranscriptionModel") as MockModel:
            MockModel.load_model.return_value = model
            result = transcribe(
                audio_path=audio_path,
                output_midi_dir=output_dir,
                **kwargs,
            )
        return result, model, output_dir

    def test_levanta_se_audio_nao_existe(self, tmp_path):
        from modules.audio_processing.transcription_muscriptor import transcribe

        with pytest.raises(FileNotFoundError, match="não encontrado"):
            transcribe(
                audio_path=tmp_path / "nao_existe.mp3",
                output_midi_dir=tmp_path / "midi",
            )

    def test_retorno_tem_chaves_corretas(self, tmp_path):
        audio = _make_audio(tmp_path)
        result, _, _ = self._run(audio, tmp_path)

        assert "midi_path" in result
        assert "model_size" in result

    def test_model_size_no_retorno(self, tmp_path):
        audio = _make_audio(tmp_path)
        result, _, _ = self._run(audio, tmp_path, model_size="medium")

        assert result["model_size"] == "medium"

    def test_midi_path_termina_com_mid(self, tmp_path):
        audio = _make_audio(tmp_path)
        result, _, _ = self._run(audio, tmp_path)

        assert result["midi_path"].endswith(".mid")

    def test_stem_padrao_usa_nome_do_audio(self, tmp_path):
        audio = tmp_path / "rock_session.mp3"
        audio.write_bytes(b"\xff\xfb")
        result, _, _ = self._run(audio, tmp_path)

        assert "rock_session" in result["midi_path"]

    def test_stem_customizado(self, tmp_path):
        audio = _make_audio(tmp_path)
        result, _, _ = self._run(audio, tmp_path, output_stem="take_2")

        assert "take_2" in result["midi_path"]

    def test_escreve_bytes_do_midi(self, tmp_path):
        """Os bytes retornados por transcribe_to_midi devem ser escritos no disco."""
        midi_bytes = b"MThd\x00\x00\x00\x06test_content"
        audio = _make_audio(tmp_path)
        result, _, _ = self._run(audio, tmp_path, midi_bytes=midi_bytes)

        midi_path = Path(result["midi_path"])
        assert midi_path.exists()
        assert midi_path.read_bytes() == midi_bytes

    def test_load_model_recebe_model_size(self, tmp_path):
        from modules.audio_processing.transcription_muscriptor import transcribe

        audio = _make_audio(tmp_path)
        with patch("muscriptor.TranscriptionModel") as MockModel:
            MockModel.load_model.return_value = _mock_model()
            transcribe(
                audio_path=audio,
                output_midi_dir=tmp_path / "midi",
                model_size="large",
            )

        MockModel.load_model.assert_called_once_with(
            weights_path="large",
            device=None,
        )

    def test_device_repassado_ao_modelo(self, tmp_path):
        from modules.audio_processing.transcription_muscriptor import transcribe

        audio = _make_audio(tmp_path)
        with patch("muscriptor.TranscriptionModel") as MockModel:
            MockModel.load_model.return_value = _mock_model()
            transcribe(
                audio_path=audio,
                output_midi_dir=tmp_path / "midi",
                device="cuda",
            )

        call_kwargs = MockModel.load_model.call_args[1]
        assert call_kwargs.get("device") == "cuda"

    def test_transcribe_to_midi_recebe_audio_path(self, tmp_path):
        from modules.audio_processing.transcription_muscriptor import transcribe

        audio = _make_audio(tmp_path)
        with patch("muscriptor.TranscriptionModel") as MockModel:
            model = _mock_model()
            MockModel.load_model.return_value = model
            transcribe(
                audio_path=audio,
                output_midi_dir=tmp_path / "midi",
            )

        call_kwargs = model.transcribe_to_midi.call_args[1]
        assert call_kwargs["audio"] == str(audio)

    def test_cria_diretorio_de_saida(self, tmp_path):
        audio = _make_audio(tmp_path)
        novo_dir = tmp_path / "novo" / "midi"
        _, _, output_dir = self._run(audio, tmp_path)
        # output_dir foi criado pela função
        assert output_dir.exists()

    def test_erro_401_vira_runtime_error_com_instrucoes(self, tmp_path):
        """Erro de autenticação do HuggingFace deve virar RuntimeError com instruções."""
        from modules.audio_processing.transcription_muscriptor import transcribe

        audio = _make_audio(tmp_path)

        with patch("muscriptor.TranscriptionModel") as MockModel:
            MockModel.load_model.side_effect = Exception("401 Unauthorized — token required")
            with pytest.raises(RuntimeError) as exc_info:
                transcribe(
                    audio_path=audio,
                    output_midi_dir=tmp_path / "midi",
                )

        assert "HuggingFace" in str(exc_info.value)
        assert "HF_TOKEN" in str(exc_info.value)

    def test_erro_generico_e_repropagado(self, tmp_path):
        """Erros que não são de autenticação devem ser propagados diretamente."""
        from modules.audio_processing.transcription_muscriptor import transcribe

        audio = _make_audio(tmp_path)

        with patch("muscriptor.TranscriptionModel") as MockModel:
            MockModel.load_model.side_effect = ValueError("modelo corrompido")
            with pytest.raises(ValueError, match="corrompido"):
                transcribe(
                    audio_path=audio,
                    output_midi_dir=tmp_path / "midi",
                )
