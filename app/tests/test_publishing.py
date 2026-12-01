"""
Testes para modules/publishing/youtube.py e modules/metadata/generator.py

Cobertura:
  - metadata/generator.generate: título, descrição e tags automáticos e explícitos
  - youtube.upload: validações de entrada, construção do body da requisição,
    upload bem-sucedido (mock da API), retry em erros transitórios
  - youtube._get_credentials: token válido existente, renovação de token expirado,
    fluxo OAuth na ausência de token
"""

import json
import time
from pathlib import Path
from unittest.mock import MagicMock, patch, PropertyMock

import pytest


# ── Fixtures ──────────────────────────────────────────────────────────────────

@pytest.fixture()
def dummy_video(tmp_path: Path) -> Path:
    """Cria um arquivo .mp4 vazio apenas para satisfazer checagens de existência."""
    p = tmp_path / "conversa_scroll.mp4"
    p.write_bytes(b"\x00" * 1024)
    return p


@pytest.fixture()
def client_secret_file(tmp_path: Path) -> Path:
    """Arquivo JSON de credenciais OAuth2 sintético."""
    secret = {
        "installed": {
            "client_id": "fake-client-id",
            "client_secret": "fake-secret",
            "redirect_uris": ["urn:ietf:wg:oauth:2.0:oob"],
            "auth_uri": "https://accounts.google.com/o/oauth2/auth",
            "token_uri": "https://oauth2.googleapis.com/token",
        }
    }
    p = tmp_path / "client_secret.json"
    p.write_text(json.dumps(secret), encoding="utf-8")
    return p


@pytest.fixture()
def token_file(tmp_path: Path) -> Path:
    """Caminho para o arquivo de token (inexistente — força fluxo OAuth)."""
    return tmp_path / "youtube_token.json"


@pytest.fixture()
def valid_token_file(tmp_path: Path) -> Path:
    """Token JSON válido (não expirado) para evitar o fluxo OAuth."""
    token_data = {
        "token": "fake-access-token",
        "refresh_token": "fake-refresh-token",
        "token_uri": "https://oauth2.googleapis.com/token",
        "client_id": "fake-client-id",
        "client_secret": "fake-secret",
        "scopes": ["https://www.googleapis.com/auth/youtube.upload"],
        "expiry": "2099-01-01T00:00:00Z",
    }
    p = tmp_path / "youtube_token.json"
    p.write_text(json.dumps(token_data), encoding="utf-8")
    return p


@pytest.fixture()
def base_settings() -> dict:
    return {
        "youtube": {
            "default_privacy": "private",
            "category": "music",
            "notify_subscribers": False,
            "metadata_defaults": {
                "title_template": "{name} — Tablatura | Violão",
                "description_template": "Música: {name}\n#tab",
                "base_tags": ["tablatura", "violão", "guitar tab"],
            },
        }
    }


# ══════════════════════════════════════════════════════════════════════════════
# Testes de metadata/generator.py
# ══════════════════════════════════════════════════════════════════════════════

class TestMetadataGenerator:
    def test_titulo_derivado_do_nome_do_arquivo(self, base_settings, tmp_path):
        from modules.metadata.generator import generate

        video = tmp_path / "conversa_scroll.mp4"
        video.touch()

        meta = generate(video, settings=base_settings)
        assert "Conversa Scroll" in meta["title"]

    def test_titulo_explicito_tem_prioridade(self, base_settings, tmp_path):
        from modules.metadata.generator import generate

        video = tmp_path / "qualquer_coisa.mp4"
        video.touch()

        meta = generate(video, title="Meu Título Especial", settings=base_settings)
        assert meta["title"] == "Meu Título Especial"

    def test_descricao_explicita_tem_prioridade(self, base_settings, tmp_path):
        from modules.metadata.generator import generate

        video = tmp_path / "musica.mp4"
        video.touch()

        meta = generate(video, description="Descrição customizada", settings=base_settings)
        assert meta["description"] == "Descrição customizada"

    def test_tags_explicitas_substituem_automaticas(self, base_settings, tmp_path):
        from modules.metadata.generator import generate

        video = tmp_path / "musica.mp4"
        video.touch()

        meta = generate(video, tags=["jazz", "piano"], settings=base_settings)
        assert meta["tags"] == ["jazz", "piano"]

    def test_tags_automaticas_incluem_base_tags(self, base_settings, tmp_path):
        from modules.metadata.generator import generate

        video = tmp_path / "blues_song.mp4"
        video.touch()

        meta = generate(video, settings=base_settings)
        # Deve conter tags da base e partes do nome do arquivo
        tag_lower = [t.lower() for t in meta["tags"]]
        assert "tablatura" in tag_lower
        assert "violão" in tag_lower

    def test_titulo_truncado_em_100_chars(self, base_settings, tmp_path):
        from modules.metadata.generator import generate

        video = tmp_path / "musica.mp4"
        video.touch()

        titulo_longo = "A" * 150
        meta = generate(video, title=titulo_longo, settings=base_settings)
        assert len(meta["title"]) == 100

    def test_descricao_truncada_em_5000_chars(self, base_settings, tmp_path):
        from modules.metadata.generator import generate

        video = tmp_path / "musica.mp4"
        video.touch()

        desc_longa = "X" * 6000
        meta = generate(video, description=desc_longa, settings=base_settings)
        assert len(meta["description"]) == 5000

    def test_privacy_e_category_vem_do_settings(self, base_settings, tmp_path):
        from modules.metadata.generator import generate

        video = tmp_path / "musica.mp4"
        video.touch()

        meta = generate(video, settings=base_settings)
        assert meta["privacy"] == "private"
        assert meta["category"] == "music"

    def test_sem_settings_usa_defaults(self, tmp_path):
        from modules.metadata.generator import generate

        video = tmp_path / "musica.mp4"
        video.touch()

        meta = generate(video)
        assert meta["title"]
        assert meta["description"]
        assert isinstance(meta["tags"], list)
        assert meta["privacy"] == "private"
        assert meta["category"] == "music"

    def test_slugify_hifem_e_underscore(self, tmp_path):
        from modules.metadata.generator import _slugify_to_title

        assert _slugify_to_title("my-great-song_v2") == "My Great Song V2"
        assert _slugify_to_title("conversa_scroll") == "Conversa Scroll"

    def test_tags_deduplicadas(self, base_settings, tmp_path):
        from modules.metadata.generator import _build_tags

        tags = _build_tags(
            "musica_tab",
            extra_tags=["tab", "guitar"],
            base_tags=["tablatura", "tab"],
        )
        # 'tab' aparece em extra_tags e base_tags — deve ser único
        assert tags.count("tab") <= 1


# ══════════════════════════════════════════════════════════════════════════════
# Testes de publishing/youtube.py — validações de entrada
# ══════════════════════════════════════════════════════════════════════════════

class TestYoutubeUploadValidations:
    def test_levanta_se_video_nao_existe(self, client_secret_file, token_file, tmp_path):
        from modules.publishing.youtube import upload

        with pytest.raises(FileNotFoundError, match="Vídeo não encontrado"):
            upload(
                video_path=tmp_path / "nao_existe.mp4",
                title="T",
                description="D",
                tags=[],
                client_secret_file=client_secret_file,
                token_file=token_file,
            )

    def test_levanta_se_client_secret_nao_existe(self, dummy_video, token_file, tmp_path):
        from modules.publishing.youtube import upload

        with pytest.raises(FileNotFoundError, match="credenciais"):
            upload(
                video_path=dummy_video,
                title="T",
                description="D",
                tags=[],
                client_secret_file=tmp_path / "nao_existe.json",
                token_file=token_file,
            )

    def test_levanta_se_privacy_invalido(self, dummy_video, client_secret_file, token_file):
        from modules.publishing.youtube import upload

        with pytest.raises(ValueError, match="Privacy inválido"):
            upload(
                video_path=dummy_video,
                title="T",
                description="D",
                tags=[],
                privacy="forbidden",
                client_secret_file=client_secret_file,
                token_file=token_file,
            )

    def test_levanta_se_category_invalida(self, dummy_video, client_secret_file, token_file):
        from modules.publishing.youtube import upload

        with pytest.raises(ValueError, match="Categoria inválida"):
            upload(
                video_path=dummy_video,
                title="T",
                description="D",
                tags=[],
                category="categoria_inexistente",
                client_secret_file=client_secret_file,
                token_file=token_file,
            )

    def test_sem_client_secret_e_sem_env_levanta(self, dummy_video, token_file, monkeypatch):
        from modules.publishing.youtube import upload

        monkeypatch.delenv("YOUTUBE_CLIENT_SECRET", raising=False)

        with pytest.raises(FileNotFoundError, match="YOUTUBE_CLIENT_SECRET"):
            upload(
                video_path=dummy_video,
                title="T",
                description="D",
                tags=[],
                token_file=token_file,
            )

    def test_client_secret_via_env(self, dummy_video, client_secret_file, token_file, monkeypatch):
        """Variável de ambiente YOUTUBE_CLIENT_SECRET deve ser usada se client_secret_file=None."""
        from modules.publishing.youtube import upload

        monkeypatch.setenv("YOUTUBE_CLIENT_SECRET", str(client_secret_file))

        # Intercepta antes de _build_service para não precisar de OAuth real
        with patch("modules.publishing.youtube._build_service") as mock_build, \
             patch("modules.publishing.youtube._resumable_upload") as mock_upload:

            mock_upload.return_value = {
                "id": "abc123",
                "snippet": {"title": "T"},
                "status": {"privacyStatus": "private"},
            }

            result = upload(
                video_path=dummy_video,
                title="T",
                description="D",
                tags=[],
                token_file=token_file,
            )

        assert result["video_id"] == "abc123"


# ══════════════════════════════════════════════════════════════════════════════
# Testes de publishing/youtube.py — upload com mock da API
# ══════════════════════════════════════════════════════════════════════════════

class TestYoutubeUploadMocked:
    def _make_mock_service(self):
        """Monta um mock do objeto retornado por googleapiclient.discovery.build."""
        fake_response = {
            "id": "dQw4w9WgXcQ",
            "snippet": {"title": "Conversa Scroll"},
            "status": {"privacyStatus": "private"},
        }
        mock_request = MagicMock()
        mock_service = MagicMock()
        mock_service.videos.return_value.insert.return_value = mock_request
        return mock_service, mock_request, fake_response

    def test_upload_bem_sucedido_retorna_video_id(
        self, dummy_video, client_secret_file, valid_token_file
    ):
        from modules.publishing.youtube import upload

        mock_service, mock_request, fake_response = self._make_mock_service()

        with patch("modules.publishing.youtube._build_service", return_value=mock_service), \
             patch("modules.publishing.youtube._resumable_upload", return_value=fake_response):

            result = upload(
                video_path=dummy_video,
                title="Conversa Scroll",
                description="Descrição do vídeo",
                tags=["tab", "violão"],
                client_secret_file=client_secret_file,
                token_file=valid_token_file,
            )

        assert result["video_id"] == "dQw4w9WgXcQ"
        assert result["video_url"] == "https://www.youtube.com/watch?v=dQw4w9WgXcQ"
        assert result["privacy"] == "private"

    def test_body_da_requisicao_tem_campos_corretos(
        self, dummy_video, client_secret_file, valid_token_file
    ):
        from modules.publishing.youtube import upload

        mock_service = MagicMock()
        fake_response = {"id": "abc", "snippet": {}, "status": {}}

        with patch("modules.publishing.youtube._build_service", return_value=mock_service), \
             patch("modules.publishing.youtube._resumable_upload", return_value=fake_response):

            upload(
                video_path=dummy_video,
                title="Meu Título",
                description="Minha descrição",
                tags=["tag1", "tag2"],
                privacy="unlisted",
                category="education",
                client_secret_file=client_secret_file,
                token_file=valid_token_file,
            )

        # Verifica o body passado para service.videos().insert()
        call_kwargs = mock_service.videos.return_value.insert.call_args.kwargs
        body = call_kwargs["body"]

        assert body["snippet"]["title"] == "Meu Título"
        assert body["snippet"]["description"] == "Minha descrição"
        assert body["snippet"]["tags"] == ["tag1", "tag2"]
        assert body["snippet"]["categoryId"] == "27"  # education
        assert body["status"]["privacyStatus"] == "unlisted"

    def test_titulo_truncado_em_100_chars_no_upload(
        self, dummy_video, client_secret_file, valid_token_file
    ):
        from modules.publishing.youtube import upload

        titulo_longo = "A" * 150
        mock_service = MagicMock()
        fake_response = {"id": "x", "snippet": {}, "status": {}}

        with patch("modules.publishing.youtube._build_service", return_value=mock_service), \
             patch("modules.publishing.youtube._resumable_upload", return_value=fake_response):

            upload(
                video_path=dummy_video,
                title=titulo_longo,
                description="D",
                tags=[],
                client_secret_file=client_secret_file,
                token_file=valid_token_file,
            )

        call_kwargs = mock_service.videos.return_value.insert.call_args.kwargs
        assert len(call_kwargs["body"]["snippet"]["title"]) == 100

    def test_notify_subscribers_passado_para_api(
        self, dummy_video, client_secret_file, valid_token_file
    ):
        from modules.publishing.youtube import upload

        mock_service = MagicMock()
        fake_response = {"id": "x", "snippet": {}, "status": {}}

        with patch("modules.publishing.youtube._build_service", return_value=mock_service), \
             patch("modules.publishing.youtube._resumable_upload", return_value=fake_response):

            upload(
                video_path=dummy_video,
                title="T",
                description="D",
                tags=[],
                client_secret_file=client_secret_file,
                token_file=valid_token_file,
                notify_subscribers=True,
            )

        call_kwargs = mock_service.videos.return_value.insert.call_args.kwargs
        assert call_kwargs["notifySubscribers"] is True


# ══════════════════════════════════════════════════════════════════════════════
# Testes de publishing/youtube.py — _resumable_upload e retry
# ══════════════════════════════════════════════════════════════════════════════

class TestResumableUpload:
    def test_upload_concluido_numa_chamada(self, dummy_video):
        from modules.publishing.youtube import _resumable_upload

        fake_response = {"id": "abc"}
        mock_request = MagicMock()
        mock_request.next_chunk.return_value = (None, fake_response)

        result = _resumable_upload(mock_request, dummy_video)
        assert result == fake_response

    def test_upload_com_progresso_intermediario(self, dummy_video):
        from modules.publishing.youtube import _resumable_upload

        fake_status = MagicMock()
        fake_status.progress.return_value = 0.5
        fake_response = {"id": "abc"}

        mock_request = MagicMock()
        mock_request.next_chunk.side_effect = [
            (fake_status, None),   # 50% progress
            (None, fake_response), # concluído
        ]

        result = _resumable_upload(mock_request, dummy_video)
        assert result == fake_response
        assert mock_request.next_chunk.call_count == 2

    def test_retry_em_erro_http_transitorio(self, dummy_video):
        from modules.publishing.youtube import _resumable_upload
        import googleapiclient.errors

        fake_response = {"id": "abc"}
        mock_request = MagicMock()

        # Simula erro 503 nas duas primeiras tentativas, depois sucesso
        http_error = googleapiclient.errors.HttpError(
            resp=MagicMock(status=503),
            content=b"Service Unavailable",
        )
        mock_request.next_chunk.side_effect = [
            http_error,
            http_error,
            (None, fake_response),
        ]

        with patch("time.sleep"):  # não espera nos testes
            result = _resumable_upload(mock_request, dummy_video)

        assert result == fake_response
        assert mock_request.next_chunk.call_count == 3

    def test_levanta_runtimeerror_apos_max_retries(self, dummy_video):
        from modules.publishing.youtube import _resumable_upload, MAX_RETRIES
        import googleapiclient.errors

        http_error = googleapiclient.errors.HttpError(
            resp=MagicMock(status=503),
            content=b"error",
        )
        mock_request = MagicMock()
        mock_request.next_chunk.side_effect = http_error

        with patch("time.sleep"), pytest.raises(RuntimeError, match="tentativas"):
            _resumable_upload(mock_request, dummy_video)

        assert mock_request.next_chunk.call_count == MAX_RETRIES + 1

    def test_erro_http_nao_transitorio_nao_faz_retry(self, dummy_video):
        from modules.publishing.youtube import _resumable_upload
        import googleapiclient.errors

        # Erro 403 (não está em RETRIABLE_STATUS_CODES) deve ser relançado imediatamente
        http_error = googleapiclient.errors.HttpError(
            resp=MagicMock(status=403),
            content=b"Forbidden",
        )
        mock_request = MagicMock()
        mock_request.next_chunk.side_effect = http_error

        with pytest.raises(googleapiclient.errors.HttpError):
            _resumable_upload(mock_request, dummy_video)

        # Sem retry: chamou apenas uma vez
        assert mock_request.next_chunk.call_count == 1


# ══════════════════════════════════════════════════════════════════════════════
# Testes de publishing/youtube.py — _get_credentials
# ══════════════════════════════════════════════════════════════════════════════

class TestGetCredentials:
    def test_usa_token_valido_existente(self, valid_token_file, client_secret_file):
        from modules.publishing.youtube import _get_credentials

        mock_creds = MagicMock()
        mock_creds.valid = True

        with patch("google.oauth2.credentials.Credentials.from_authorized_user_file",
                   return_value=mock_creds):
            creds = _get_credentials(client_secret_file, valid_token_file)

        assert creds is mock_creds

    def test_renova_token_expirado(self, valid_token_file, client_secret_file, tmp_path):
        from modules.publishing.youtube import _get_credentials

        mock_creds = MagicMock()
        mock_creds.valid = False
        mock_creds.expired = True
        mock_creds.refresh_token = "fake-refresh"

        with patch("google.oauth2.credentials.Credentials.from_authorized_user_file",
                   return_value=mock_creds), \
             patch("google.auth.transport.requests.Request"), \
             patch("modules.publishing.youtube._save_token"):

            creds = _get_credentials(client_secret_file, valid_token_file)

        mock_creds.refresh.assert_called_once()
        assert creds is mock_creds

    def test_fluxo_oauth_quando_sem_token(self, client_secret_file, token_file):
        from modules.publishing.youtube import _get_credentials

        mock_creds = MagicMock()

        with patch("google_auth_oauthlib.flow.InstalledAppFlow.from_client_secrets_file"), \
             patch("modules.publishing.youtube._run_console_flow", return_value=mock_creds), \
             patch("modules.publishing.youtube._save_token"), \
             patch.dict("os.environ", {"DISPLAY": "", "WAYLAND_DISPLAY": ""}, clear=False):

            creds = _get_credentials(client_secret_file, token_file)

        assert creds is mock_creds

    def test_fluxo_oauth_headless_usa_console(self, client_secret_file, token_file, monkeypatch):
        from modules.publishing.youtube import _get_credentials

        monkeypatch.delenv("DISPLAY", raising=False)
        monkeypatch.delenv("WAYLAND_DISPLAY", raising=False)

        mock_creds = MagicMock()

        with patch("google_auth_oauthlib.flow.InstalledAppFlow.from_client_secrets_file"), \
             patch("modules.publishing.youtube._run_console_flow", return_value=mock_creds) as mock_console, \
             patch("modules.publishing.youtube._save_token"):

            creds = _get_credentials(client_secret_file, token_file)

        mock_console.assert_called_once()
        assert creds is mock_creds

    def test_run_console_flow_usa_codigo_colado(self, client_secret_file, tmp_path):
        from modules.publishing.youtube import _run_console_flow

        mock_flow = MagicMock()
        mock_flow.authorization_url.return_value = ("https://accounts.google.com/fake", {})
        mock_flow.credentials = MagicMock()

        with patch("builtins.input", return_value="4/fake-auth-code"), \
             patch("webbrowser.open"):
            creds = _run_console_flow(mock_flow)

        mock_flow.fetch_token.assert_called_once_with(code="4/fake-auth-code")
        assert creds is mock_flow.credentials

    def test_run_console_flow_sem_codigo_levanta(self):
        from modules.publishing.youtube import _run_console_flow

        mock_flow = MagicMock()
        mock_flow.authorization_url.return_value = ("https://accounts.google.com/fake", {})

        with patch("builtins.input", return_value=""), \
             patch("webbrowser.open"), \
             pytest.raises(RuntimeError, match="cancelada"):
            _run_console_flow(mock_flow)
