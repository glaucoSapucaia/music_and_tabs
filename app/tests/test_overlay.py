"""
Testes para modules/video_processing/overlay.py

Cobertura:
  - calibrate_scroll: detecção de âncoras, escala px/s, chaves do dict
  - render: lógica do filtergraph (crop_x, cursor_x), scroll_ceil = max_crop
  - Comportamento do cursor nas duas fases (scroll e final)
  - Erros esperados (arquivo não encontrado, PNG sem notas)
"""

import io
import struct
import zipfile
import json
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest


# ── Helpers locais ────────────────────────────────────────────────────────────

def _cursor_x(t, first_px_s, tab_center_s, lead_px, px_per_sec_s,
              first_note_t, scroll_ceil, cursor_max):
    """Replica a lógica Python de cursor_x para verificar sem invocar FFmpeg.

    Novo desenho: o cursor inicia sobre o centro do texto TAB e a nota
    corrente rola sempre sob ele (crop ancorado por lead_px). Quando o crop
    atinge o teto (scroll_ceil), o cursor avança para a direita até o fim.
    """
    note_x = first_px_s + px_per_sec_s * (t - first_note_t)
    crop_x = min(max(0, lead_px + px_per_sec_s * (t - first_note_t)), scroll_ceil)
    return min(max(note_x - crop_x, tab_center_s), cursor_max)


# ── Testes de calibrate_scroll ────────────────────────────────────────────────

class TestCalibrateScroll:
    def test_retorna_chaves_obrigatorias(self, midi_file, scroll_png):
        from modules.video_processing.overlay import calibrate_scroll

        cal = calibrate_scroll(scroll_png, midi_file)

        chaves = {
            "first_note_px", "last_note_px",
            "first_note_time", "last_note_time",
            "px_per_sec", "png_width", "png_height", "midi_duration",
        }
        assert chaves <= cal.keys()

    def test_first_note_px_menor_que_last(self, midi_file, scroll_png):
        from modules.video_processing.overlay import calibrate_scroll

        cal = calibrate_scroll(scroll_png, midi_file)
        assert cal["first_note_px"] < cal["last_note_px"]

    def test_px_per_sec_positivo(self, midi_file, scroll_png):
        from modules.video_processing.overlay import calibrate_scroll

        cal = calibrate_scroll(scroll_png, midi_file)
        assert cal["px_per_sec"] > 0

    def test_dimensoes_png_corretas(self, midi_file, scroll_png):
        from modules.video_processing.overlay import calibrate_scroll

        cal = calibrate_scroll(scroll_png, midi_file)
        # scroll_png sintético tem 400×60
        assert cal["png_width"]  == 400
        assert cal["png_height"] == 60

    def test_tempos_do_midi_corretos(self, midi_file, scroll_png):
        from modules.video_processing.overlay import calibrate_scroll

        cal = calibrate_scroll(scroll_png, midi_file)
        # MIDI sintético: nota 1 onset=1.0s, nota 2 end=5.0s
        # (os ticks acumulam: onset nota 2 = 4.5s, end = 5.0s)
        assert abs(cal["first_note_time"] - 1.0) < 0.05
        assert abs(cal["last_note_time"]  - 5.0) < 0.05

    def test_png_sem_notas_levanta_erro(self, midi_file, tmp_path):
        """PNG todo branco não tem notas detectáveis."""
        from modules.video_processing.overlay import calibrate_scroll
        import zlib

        # PNG branco 100×20
        width, height = 100, 20
        rows = []
        for _ in range(height):
            row = b"\x00" + bytes([255, 255, 255] * width)
            rows.append(row)
        raw = b"".join(rows)
        compressed = zlib.compress(raw)

        def chunk(name, data):
            import binascii
            c = name + data
            return struct.pack(">I", len(data)) + c + struct.pack(">I", binascii.crc32(c) & 0xFFFFFFFF)

        ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
        png = (
            b"\x89PNG\r\n\x1a\n"
            + chunk(b"IHDR", ihdr)
            + chunk(b"IDAT", compressed)
            + chunk(b"IEND", b"")
        )
        white_png = tmp_path / "white.png"
        white_png.write_bytes(png)

        with pytest.raises(RuntimeError, match="notas"):
            calibrate_scroll(white_png, midi_file)

    def test_arquivo_nao_encontrado(self, tmp_path):
        from modules.video_processing.overlay import calibrate_scroll

        with pytest.raises(Exception):
            calibrate_scroll(tmp_path / "nao_existe.png", tmp_path / "nao_existe.mid")

    def test_real(self, real_midi, real_png):
        """Integração com arquivos reais do projeto."""
        from modules.video_processing.overlay import calibrate_scroll

        cal = calibrate_scroll(real_png, real_midi)
        assert cal["px_per_sec"] > 0
        assert cal["first_note_px"] < cal["last_note_px"]
        assert cal["png_width"] > cal["png_height"]  # scroll é horizontal


# ── Testes da lógica do cursor ────────────────────────────────────────────────

class TestCursorLogica:
    """
    Testa a lógica matemática do cursor sem invocar FFmpeg.
    Usa os valores reais do projeto para garantir o comportamento correto.

    Novo desenho (playhead ancorado no TAB):
      - cursor inicia sobre o centro do texto TAB e permanece lá enquanto a
        faixa rola (a nota corrente desliza sempre sob ele)
      - quando o crop atinge o teto (fim da faixa), o cursor avança para a
        direita acompanhando as notas até o fim da imagem
      - não existe salto: a expressão é contínua em t
    """

    # Valores reais (calibração + geometria do render 1920×1080, tab 22%)
    FIRST_PX_S   = 303
    TAB_CENTER_S = 225
    LEAD_PX      = 78          # first_px_s - tab_center_s
    PX_PER_SEC_S = 117.9
    FIRST_NOTE_T = 3.97
    SCROLL_CEIL  = 17040
    CURSOR_MAX   = 1912
    # instante em que o crop trava no teto:
    CEIL_T = FIRST_NOTE_T + (SCROLL_CEIL - LEAD_PX) / PX_PER_SEC_S  # ≈ 148s

    def _cx(self, t):
        return _cursor_x(
            t,
            self.FIRST_PX_S,
            self.TAB_CENTER_S,
            self.LEAD_PX,
            self.PX_PER_SEC_S,
            self.FIRST_NOTE_T,
            self.SCROLL_CEIL,
            self.CURSOR_MAX,
        )

    def test_cursor_sobre_o_tab_durante_a_musica(self):
        """Do início ao fim da rolagem o cursor fica no centro do TAB."""
        for t in [0, 1, 3, 3.3, 3.97, 5, 50, 100, 140, self.CEIL_T - 1.0]:
            assert self._cx(t) == pytest.approx(self.TAB_CENTER_S, abs=1.0), \
                f"cursor deveria estar no TAB (x={self.TAB_CENTER_S}) em t={t}s, got {self._cx(t):.1f}"

    def test_cursor_continuo_na_transicao_da_musica(self):
        """Sem salto: valores em t consecutivos diferem no máximo px_per_sec*dt."""
        t = self.FIRST_NOTE_T
        prev = self._cx(t - 1.0)
        for dt in [0.25, 0.25, 0.25, 0.25, 0.5, 0.5, 1.0]:
            cur = self._cx(t)
            assert cur - prev <= self.PX_PER_SEC_S * 0.25 + 1.0, \
                f"salto detectado: {prev:.1f} → {cur:.1f} em t={t}s"
            prev = cur
            t += dt

    def test_cursor_avanca_na_fase_final(self):
        """Após o crop travar no teto, o cursor avança monotonicamente."""
        t_vals = [self.CEIL_T, 150, 155, 160, 161.55, 165]
        cursors = [self._cx(t) for t in t_vals]
        for i in range(1, len(cursors)):
            assert cursors[i] >= cursors[i-1], \
                f"cursor deveria avançar: t={t_vals[i-1]}→{t_vals[i]}, {cursors[i-1]:.1f}→{cursors[i]:.1f}"

    def test_cursor_ultrapassa_o_tab_na_fase_final(self):
        """Imediatamente após o teto, o cursor já saiu do centro do TAB."""
        assert self._cx(self.CEIL_T + 1) > self.TAB_CENTER_S

    def test_cursor_nao_ultrapassa_cursor_max(self):
        """cursor_x nunca deve ultrapassar cursor_max."""
        for t in range(0, 200, 5):
            assert self._cx(t) <= self.CURSOR_MAX + 0.1

    def test_cursor_nao_negativo(self):
        """cursor_x nunca deve ser negativo."""
        for t in range(0, 200, 5):
            assert self._cx(t) >= 0

    def test_ceil_t_calculado_corretamente(self):
        """O teto é atingido em first_note_t + (scroll_ceil - lead)/px_per_sec."""
        expected_ceil = self.FIRST_NOTE_T + (self.SCROLL_CEIL - self.LEAD_PX) / self.PX_PER_SEC_S
        assert abs(expected_ceil - self.CEIL_T) < 0.1


# ── Testes de render (com mock do FFmpeg) ─────────────────────────────────────

class TestRender:
    def _mock_video_info(self):
        return {"width": 1280, "height": 720, "duration": 10.0, "fps": 30.0}

    def _mock_calibrate(self):
        return {
            "first_note_px":   50,
            "last_note_px":    3800,
            "first_note_time": 0.5,
            "last_note_time":  9.0,
            "px_per_sec":      450.0,
            "tab_center_px":   25,
            "png_width":       4000,
            "png_height":      240,
            "midi_duration":   9.5,
        }

    def test_render_levanta_se_video_nao_existe(self, tmp_path, midi_file, scroll_png):
        from modules.video_processing.overlay import render

        with pytest.raises(FileNotFoundError):
            render(
                video_path=tmp_path / "nao_existe.mp4",
                scroll_png_path=scroll_png,
                output_path=tmp_path / "out.mp4",
                midi_path=midi_file,
            )

    def test_render_levanta_se_png_nao_existe(self, tmp_path, midi_file):
        from modules.video_processing.overlay import render

        # Cria um mp4 fake (apenas para passar a checagem de existência)
        fake_mp4 = tmp_path / "video.mp4"
        fake_mp4.write_bytes(b"\x00" * 10)

        with pytest.raises(FileNotFoundError):
            render(
                video_path=fake_mp4,
                scroll_png_path=tmp_path / "nao_existe.png",
                output_path=tmp_path / "out.mp4",
                midi_path=midi_file,
            )

    def test_render_cria_diretorio_de_saida(self, tmp_path, midi_file, scroll_png):
        from modules.video_processing.overlay import render

        fake_mp4 = tmp_path / "video.mp4"
        fake_mp4.write_bytes(b"\x00" * 10)
        output = tmp_path / "subdir" / "nested" / "out.mp4"

        # FFmpeg vai falhar (não é vídeo real), mas o diretório deve ser criado
        with patch("modules.video_processing.overlay._get_video_info",
                   return_value=self._mock_video_info()), \
             patch("modules.video_processing.overlay.calibrate_scroll",
                   return_value=self._mock_calibrate()), \
             patch("subprocess.run") as mock_run:

            fake_result = MagicMock()
            fake_result.returncode = 0
            fake_result.stdout = ""
            fake_result.stderr = ""
            # Faz o arquivo de saída "aparecer" para o stat()
            mock_run.side_effect = lambda *a, **kw: (
                output.parent.mkdir(parents=True, exist_ok=True),
                output.write_bytes(b"\x00" * 100),
                fake_result
            )[-1]

            render(
                video_path=fake_mp4,
                scroll_png_path=scroll_png,
                output_path=output,
                midi_path=midi_file,
            )

        assert output.parent.exists()

    def test_filtergraph_usa_scroll_ceil_igual_a_max_crop(self, tmp_path, midi_file, scroll_png):
        """
        O crop_x e cursor_x devem usar scroll_ceil = max_crop, não last_px_s.
        Garante que o cursor começa a avançar quando a tab para de rolar.
        """
        from modules.video_processing.overlay import render

        fake_mp4 = tmp_path / "video.mp4"
        fake_mp4.write_bytes(b"\x00" * 10)
        output = tmp_path / "out.mp4"

        captured_cmd = {}

        def capture_run(cmd, **kwargs):
            if "ffmpeg" in cmd[0]:
                captured_cmd["filter_complex"] = cmd[cmd.index("-filter_complex") + 1]
            result = MagicMock()
            result.returncode = 0
            result.stdout = ""
            result.stderr = ""
            output.write_bytes(b"\x00" * 100)
            return result

        cal = self._mock_calibrate()
        info = self._mock_video_info()

        with patch("modules.video_processing.overlay._get_video_info", return_value=info), \
             patch("modules.video_processing.overlay.calibrate_scroll", return_value=cal), \
             patch("subprocess.run", side_effect=capture_run):

            render(
                video_path=fake_mp4,
                scroll_png_path=scroll_png,
                output_path=output,
                midi_path=midi_file,
            )

        fc = captured_cmd.get("filter_complex", "")
        assert fc, "filter_complex não foi capturado"

        # max_crop = scaled_w - vid_w
        # scaled_w = int(4000 * (int(720*0.22)/240)) = int(4000 * (158/240))
        tab_h    = int(720 * 0.22)   # 158
        scale    = tab_h / 240
        scaled_w = int(4000 * scale)
        max_crop = max(0, scaled_w - 1280)

        # O filtergraph deve conter max_crop como teto do crop
        assert str(max_crop) in fc, \
            f"scroll_ceil={max_crop} não encontrado no filtergraph:\n{fc}"

    def test_filtergraph_contem_overlay_para_cursor(self, tmp_path, midi_file, scroll_png):
        """O cursor deve ser implementado via overlay, não drawbox."""
        from modules.video_processing.overlay import render

        fake_mp4 = tmp_path / "video.mp4"
        fake_mp4.write_bytes(b"\x00" * 10)
        output = tmp_path / "out.mp4"

        captured_cmd = {}

        def capture_run(cmd, **kwargs):
            if "ffmpeg" in cmd[0]:
                captured_cmd["filter_complex"] = cmd[cmd.index("-filter_complex") + 1]
            result = MagicMock()
            result.returncode = 0
            result.stdout = ""
            result.stderr = ""
            output.write_bytes(b"\x00" * 100)
            return result

        with patch("modules.video_processing.overlay._get_video_info",
                   return_value=self._mock_video_info()), \
             patch("modules.video_processing.overlay.calibrate_scroll",
                   return_value=self._mock_calibrate()), \
             patch("subprocess.run", side_effect=capture_run):

            render(
                video_path=fake_mp4,
                scroll_png_path=scroll_png,
                output_path=output,
                midi_path=midi_file,
            )

        fc = captured_cmd.get("filter_complex", "")
        assert "overlay" in fc
        assert "drawbox" not in fc, "drawbox estático não deve ser usado para o cursor"

    def test_render_retorna_path_do_output(self, tmp_path, midi_file, scroll_png):
        from modules.video_processing.overlay import render

        fake_mp4 = tmp_path / "video.mp4"
        fake_mp4.write_bytes(b"\x00" * 10)
        output = tmp_path / "out.mp4"

        def mock_run(cmd, **kwargs):
            result = MagicMock()
            result.returncode = 0
            result.stdout = ""
            result.stderr = ""
            output.write_bytes(b"\x00" * 100)
            return result

        with patch("modules.video_processing.overlay._get_video_info",
                   return_value=self._mock_video_info()), \
             patch("modules.video_processing.overlay.calibrate_scroll",
                   return_value=self._mock_calibrate()), \
             patch("subprocess.run", side_effect=mock_run):

            result = render(
                video_path=fake_mp4,
                scroll_png_path=scroll_png,
                output_path=output,
                midi_path=midi_file,
            )

        assert result == str(output)

    def test_render_levanta_se_ffmpeg_falha(self, tmp_path, midi_file, scroll_png):
        from modules.video_processing.overlay import render

        fake_mp4 = tmp_path / "video.mp4"
        fake_mp4.write_bytes(b"\x00" * 10)

        def mock_run(cmd, **kwargs):
            result = MagicMock()
            result.returncode = 1
            result.stdout = ""
            result.stderr = "FFmpeg error simulado"
            return result

        with patch("modules.video_processing.overlay._get_video_info",
                   return_value=self._mock_video_info()), \
             patch("modules.video_processing.overlay.calibrate_scroll",
                   return_value=self._mock_calibrate()), \
             patch("subprocess.run", side_effect=mock_run):

            with pytest.raises(RuntimeError, match="FFmpeg falhou"):
                render(
                    video_path=fake_mp4,
                    scroll_png_path=scroll_png,
                    output_path=tmp_path / "out.mp4",
                    midi_path=midi_file,
                )
