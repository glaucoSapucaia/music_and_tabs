"""
Testes para modules/video_processing/sync.py

Cobertura:
  - detect_offset: offset correto com sinal sintético, arquivo inexistente,
    áudio silencioso, vídeo mais curto que o template
  - _extract_audio: falha quando ffmpeg não retorna dados
"""

import struct
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pytest


# ── Helpers ───────────────────────────────────────────────────────────────────

def _sine_wave(freq: float, duration: float, sr: int = 8000) -> np.ndarray:
    t = np.linspace(0, duration, int(sr * duration), endpoint=False)
    return (np.sin(2 * np.pi * freq * t) * 0.8).astype(np.float32)


def _to_f32le_bytes(arr: np.ndarray) -> bytes:
    return arr.tobytes()


def _make_audio_file(tmp_path: Path, name: str = "audio.wav") -> Path:
    """Cria um arquivo vazio com o nome correto (conteúdo mockado via ffmpeg)."""
    p = tmp_path / name
    p.write_bytes(b"\x00")
    return p


# ── Testes de _extract_audio ──────────────────────────────────────────────────

class TestExtractAudio:
    def test_levanta_se_ffmpeg_nao_retorna_dados(self, tmp_path):
        from modules.video_processing.sync import _extract_audio

        dummy = tmp_path / "dummy.wav"
        dummy.write_bytes(b"\x00")

        with patch("subprocess.run") as mock_run:
            mock_run.return_value = MagicMock(stdout=b"", stderr=b"error")
            with pytest.raises(RuntimeError, match="ffmpeg"):
                _extract_audio(dummy, sr=8000)

    def test_retorna_array_float32(self, tmp_path):
        from modules.video_processing.sync import _extract_audio

        dummy = tmp_path / "dummy.wav"
        dummy.write_bytes(b"\x00")

        fake_samples = _sine_wave(440, 2.0, sr=8000)
        with patch("subprocess.run") as mock_run:
            mock_run.return_value = MagicMock(
                stdout=_to_f32le_bytes(fake_samples),
                stderr=b"",
            )
            result = _extract_audio(dummy, sr=8000)

        assert result.dtype == np.float32
        assert len(result) == len(fake_samples)


# ── Testes de detect_offset ───────────────────────────────────────────────────

class TestDetectOffset:
    def _mock_extract(self, wav_signal: np.ndarray, offset_samples: int) -> callable:
        """
        Retorna um mock de _extract_audio que simula:
          - chamada 1 (audio_path) → wav_signal
          - chamada 2 (video_path) → sinal de vídeo com wav embutido em offset_samples
        """
        sr = 8000
        # Vídeo: ruído + sinal do wav deslocado
        video_len = offset_samples + len(wav_signal) + sr * 5
        video = (np.random.default_rng(42).random(video_len) * 0.05).astype(np.float32)
        video[offset_samples : offset_samples + len(wav_signal)] += wav_signal * 0.9

        calls = iter([wav_signal.copy(), video])

        def _mock(*args, **kwargs):
            return next(calls)

        return _mock

    def test_offset_zero(self, tmp_path):
        from modules.video_processing.sync import detect_offset

        sr = 8000
        signal = _sine_wave(440, 15.0, sr=sr)
        audio_p = _make_audio_file(tmp_path, "audio.wav")
        video_p = _make_audio_file(tmp_path, "video.mp4")

        with patch("modules.video_processing.sync._extract_audio",
                   side_effect=self._mock_extract(signal, offset_samples=0)):
            offset = detect_offset(audio_p, video_p)

        assert abs(offset) < 0.5  # tolerância de meio segundo

    def test_offset_de_10_segundos(self, tmp_path):
        from modules.video_processing.sync import detect_offset

        sr = 8000
        expected_offset = 10.0
        signal = _sine_wave(440, 15.0, sr=sr)
        audio_p = _make_audio_file(tmp_path, "audio.wav")
        video_p = _make_audio_file(tmp_path, "video.mp4")

        with patch("modules.video_processing.sync._extract_audio",
                   side_effect=self._mock_extract(signal, offset_samples=int(expected_offset * sr))):
            offset = detect_offset(audio_p, video_p)

        assert abs(offset - expected_offset) < 0.5

    def test_offset_de_11_segundos(self, tmp_path):
        """Validação com o offset medido empiricamente (11.267s)."""
        from modules.video_processing.sync import detect_offset

        sr = 8000
        expected_offset = 11.267
        signal = _sine_wave(440, 15.0, sr=sr)
        audio_p = _make_audio_file(tmp_path, "audio.wav")
        video_p = _make_audio_file(tmp_path, "video.mp4")

        with patch("modules.video_processing.sync._extract_audio",
                   side_effect=self._mock_extract(signal, offset_samples=int(expected_offset * sr))):
            offset = detect_offset(audio_p, video_p)

        assert abs(offset - expected_offset) < 0.5

    def test_levanta_se_audio_nao_existe(self, tmp_path):
        from modules.video_processing.sync import detect_offset

        video_p = _make_audio_file(tmp_path, "video.mp4")
        with pytest.raises(FileNotFoundError):
            detect_offset(tmp_path / "nao_existe.wav", video_p)

    def test_levanta_se_video_nao_existe(self, tmp_path):
        from modules.video_processing.sync import detect_offset

        audio_p = _make_audio_file(tmp_path, "audio.wav")
        with pytest.raises(FileNotFoundError):
            detect_offset(audio_p, tmp_path / "nao_existe.mp4")

    def test_levanta_se_template_e_silencio(self, tmp_path):
        from modules.video_processing.sync import detect_offset

        sr = 8000
        silencio = np.zeros(sr * 15, dtype=np.float32)
        video = _sine_wave(440, 30.0, sr=sr)

        audio_p = _make_audio_file(tmp_path, "audio.wav")
        video_p = _make_audio_file(tmp_path, "video.mp4")

        with patch("modules.video_processing.sync._extract_audio",
                   side_effect=iter([silencio, video])):
            with pytest.raises(RuntimeError, match="silêncio"):
                detect_offset(audio_p, video_p)

    def test_levanta_se_video_mais_curto_que_template(self, tmp_path):
        from modules.video_processing.sync import detect_offset

        sr = 8000
        # Template 15s, vídeo só 5s
        wav = _sine_wave(440, 15.0, sr=sr)
        vid = _sine_wave(220, 5.0, sr=sr)

        audio_p = _make_audio_file(tmp_path, "audio.wav")
        video_p = _make_audio_file(tmp_path, "video.mp4")

        with patch("modules.video_processing.sync._extract_audio",
                   side_effect=iter([wav, vid])):
            with pytest.raises(ValueError, match="mais curto"):
                detect_offset(audio_p, video_p)

    def test_offset_via_override_no_render_cli(self, tmp_path):
        """--offset no CLI deve pular a detecção automática."""
        from typer.testing import CliRunner
        from main import app

        # Arquivos dummy para o CLI não reclamar de existência
        video = tmp_path / "v.mp4"
        midi  = tmp_path / "m.mid"
        png   = tmp_path / "s.png"
        video.write_bytes(b"\x00")
        midi.write_bytes(b"\x00")
        png.write_bytes(b"\x00")

        with patch("modules.video_processing.sync.detect_offset") as mock_sync, \
             patch("modules.video_processing.overlay.render") as mock_render, \
             patch("pretty_midi.PrettyMIDI") as mock_midi:

            mock_midi.return_value.get_end_time.return_value = 60.0
            out_file = tmp_path / "output.mp4"
            out_file.write_bytes(b"\x00" * 1024)
            mock_render.return_value = str(out_file)

            runner = CliRunner()
            result = runner.invoke(app, [
                "render", str(video), str(midi), str(png),
                "--offset", "5.0",
            ])

        # Com --offset explícito, detect_offset não deve ser chamado
        mock_sync.assert_not_called()
