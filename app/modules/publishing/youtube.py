"""
Módulo de publicação no YouTube via YouTube Data API v3.

Fluxo de autenticação:
  1. Na primeira execução, abre o navegador para o usuário autorizar o acesso
     (OAuth 2.0 — escopo youtube.upload).
  2. O token resultante é salvo em YOUTUBE_TOKEN_FILE (default: config/youtube_token.json)
     e reutilizado nas execuções seguintes. Quando expira, é renovado automaticamente.

Pré-requisitos:
  - Criar um projeto no Google Cloud Console, habilitar a YouTube Data API v3 e baixar
    o arquivo "OAuth 2.0 Client IDs" (tipo Desktop app) como JSON.
  - Definir a variável de ambiente YOUTUBE_CLIENT_SECRET apontando para esse arquivo
    ou passar o caminho via argumento client_secret_file.

Referência:
  https://developers.google.com/youtube/v3/guides/uploading_a_video
"""

from __future__ import annotations

import os
import time
from pathlib import Path
from typing import Optional

from loguru import logger

# Importações do Google com mensagem clara se não estiverem instaladas
try:
    import google.oauth2.credentials
    import google_auth_oauthlib.flow
    import googleapiclient.discovery
    import googleapiclient.errors
    import googleapiclient.http
    import httplib2
except ImportError as exc:  # pragma: no cover
    raise ImportError(
        "Dependências do Google não encontradas. "
        "Execute: uv add google-api-python-client google-auth-httplib2 google-auth-oauthlib"
    ) from exc

# ── Constantes ────────────────────────────────────────────────────────────────

SCOPES = ["https://www.googleapis.com/auth/youtube.upload"]
API_SERVICE_NAME = "youtube"
API_VERSION = "v3"

# Número máximo de tentativas em caso de erro transitório (5xx)
MAX_RETRIES = 10
RETRIABLE_STATUS_CODES = {500, 502, 503, 504}
RETRIABLE_EXCEPTIONS = (
    httplib2.HttpLib2Error,
    IOError,
    googleapiclient.errors.HttpError,
)

# Tamanho do chunk de upload: 8 MB (mínimo aceito pela API: 256 KB)
CHUNK_SIZE = 8 * 1024 * 1024  # 8 MB

# Mapeamento de categoria → ID do YouTube
# https://developers.google.com/youtube/v3/docs/videoCategories
CATEGORY_IDS = {
    "music": "10",
    "education": "27",
    "scitech": "28",
    "entertainment": "24",
    "howto": "26",
    "gaming": "20",
    "film": "1",
}


# ── Autenticação ─────────────────────────────────────────────────────────────

def _get_credentials(
    client_secret_file: Path,
    token_file: Path,
) -> google.oauth2.credentials.Credentials:
    """Retorna credenciais OAuth2, renovando ou solicitando autorização quando necessário."""
    from google.auth.transport.requests import Request
    from google.oauth2.credentials import Credentials

    creds: Optional[Credentials] = None

    if token_file.exists():
        try:
            creds = Credentials.from_authorized_user_file(str(token_file), SCOPES)
        except Exception as e:
            logger.warning(f"Token salvo inválido, forçando nova autenticação: {e}")
            creds = None

    if creds and creds.valid:
        return creds

    if creds and creds.expired and creds.refresh_token:
        logger.info("Token expirado. Renovando automaticamente...")
        creds.refresh(Request())
        _save_token(creds, token_file)
        return creds

    # Primeira execução: fluxo OAuth interativo
    flow = google_auth_oauthlib.flow.InstalledAppFlow.from_client_secrets_file(
        str(client_secret_file), SCOPES
    )

    # Detecta se há display gráfico disponível (evita travar em SSH/headless)
    has_display = bool(os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY"))

    if has_display:
        logger.info("Display detectado. Tentando abrir navegador...")
        try:
            creds = flow.run_local_server(port=0)
        except Exception:
            logger.warning("Falha ao abrir o navegador. Usando fluxo de console.")
            creds = _run_console_flow(flow)
    else:
        logger.info("Ambiente headless/SSH. Usando fluxo de console.")
        creds = _run_console_flow(flow)

    _save_token(creds, token_file)
    return creds


def _run_console_flow(
    flow: google_auth_oauthlib.flow.InstalledAppFlow,
) -> google.oauth2.credentials.Credentials:
    """Fluxo OAuth via terminal: imprime a URL, aguarda o código colado pelo usuário.

    Funciona em qualquer ambiente (SSH, containers, WSL sem display gráfico).
    """
    import webbrowser

    flow.redirect_uri = "urn:ietf:wg:oauth:2.0:oob"

    auth_url, _ = flow.authorization_url(
        access_type="offline",
        include_granted_scopes="true",
        prompt="consent",
    )

    print("\n" + "=" * 72)
    print("AUTORIZAÇÃO DO YOUTUBE — abra a URL abaixo no seu navegador:")
    print("=" * 72)
    print(f"\n{auth_url}\n")
    print("=" * 72)
    print("Após autorizar, você receberá um código de verificação.")
    print("Cole o código aqui e pressione Enter.")
    print()

    # Tenta abrir o browser de qualquer forma (pode funcionar em WSL/desktop remoto)
    try:
        webbrowser.open(auth_url, new=1)
    except Exception:
        pass

    code = input("Código de autorização: ").strip()
    if not code:
        raise RuntimeError("Nenhum código fornecido. Autorização cancelada.")

    flow.fetch_token(code=code)
    return flow.credentials


def _save_token(creds: google.oauth2.credentials.Credentials, token_file: Path) -> None:
    token_file.parent.mkdir(parents=True, exist_ok=True)
    token_file.write_text(creds.to_json(), encoding="utf-8")
    logger.info(f"Token salvo em: {token_file}")


def _build_service(
    client_secret_file: Path,
    token_file: Path,
) -> googleapiclient.discovery.Resource:
    creds = _get_credentials(client_secret_file, token_file)
    return googleapiclient.discovery.build(
        API_SERVICE_NAME,
        API_VERSION,
        credentials=creds,
        cache_discovery=False,
    )


# ── Upload ────────────────────────────────────────────────────────────────────

def upload(
    video_path: Path,
    title: str,
    description: str,
    tags: list[str],
    *,
    category: str = "music",
    privacy: str = "private",
    client_secret_file: Optional[Path] = None,
    token_file: Optional[Path] = None,
    notify_subscribers: bool = False,
) -> dict:
    """Faz upload de um vídeo para o YouTube e retorna os metadados da resposta.

    Args:
        video_path: Caminho para o arquivo de vídeo (.mp4).
        title: Título do vídeo (max 100 chars).
        description: Descrição do vídeo (max 5000 chars).
        tags: Lista de tags (max 500 chars somados).
        category: Categoria — 'music', 'education', 'entertainment', etc.
        privacy: 'private' | 'unlisted' | 'public'.
        client_secret_file: Caminho para o arquivo de credenciais OAuth2 JSON.
            Se None, usa a variável de ambiente YOUTUBE_CLIENT_SECRET.
        token_file: Onde salvar/ler o token de acesso.
            Se None, usa a variável de ambiente YOUTUBE_TOKEN_FILE
            ou o default 'config/youtube_token.json'.
        notify_subscribers: Se True, notifica os inscritos do canal (default False).

    Returns:
        dict com os campos retornados pela API (id, snippet, status, etc.)

    Raises:
        FileNotFoundError: Se o vídeo ou o arquivo de credenciais não existir.
        ValueError: Se privacidade ou categoria forem inválidas.
        RuntimeError: Se o upload falhar após MAX_RETRIES tentativas.
    """
    video_path = Path(video_path)
    if not video_path.exists():
        raise FileNotFoundError(f"Vídeo não encontrado: {video_path}")

    # Resolve credenciais
    if client_secret_file is None:
        env_secret = os.environ.get("YOUTUBE_CLIENT_SECRET")
        if not env_secret:
            raise FileNotFoundError(
                "Arquivo de credenciais OAuth2 não encontrado. "
                "Defina YOUTUBE_CLIENT_SECRET no .env ou passe --client-secret."
            )
        client_secret_file = Path(env_secret)

    if not client_secret_file.exists():
        raise FileNotFoundError(f"Arquivo de credenciais não encontrado: {client_secret_file}")

    if token_file is None:
        env_token = os.environ.get("YOUTUBE_TOKEN_FILE", "config/youtube_token.json")
        token_file = Path(env_token)

    # Valida privacy
    valid_privacy = {"private", "unlisted", "public"}
    if privacy not in valid_privacy:
        raise ValueError(f"Privacy inválido: '{privacy}'. Use: {valid_privacy}")

    # Resolve category ID
    category_id = CATEGORY_IDS.get(category.lower())
    if category_id is None:
        raise ValueError(
            f"Categoria inválida: '{category}'. Use: {list(CATEGORY_IDS.keys())}"
        )

    # Trunca campos para os limites da API
    title = title[:100]
    description = description[:5000]
    # Tags: soma de todos os caracteres ≤ 500
    trimmed_tags: list[str] = []
    total_len = 0
    for tag in tags:
        tag = tag[:30]  # cada tag: max 30 chars
        if total_len + len(tag) > 500:
            break
        trimmed_tags.append(tag)
        total_len += len(tag)

    logger.info(f"Iniciando upload: '{title}' ({video_path.name}) — privacy={privacy}")

    service = _build_service(client_secret_file, token_file)

    body = {
        "snippet": {
            "title": title,
            "description": description,
            "tags": trimmed_tags,
            "categoryId": category_id,
            "defaultLanguage": "pt",
            "defaultAudioLanguage": "pt",
        },
        "status": {
            "privacyStatus": privacy,
            "selfDeclaredMadeForKids": False,
        },
    }

    media = googleapiclient.http.MediaFileUpload(
        str(video_path),
        mimetype="video/mp4",
        chunksize=CHUNK_SIZE,
        resumable=True,
    )

    request = service.videos().insert(
        part=",".join(body.keys()),
        body=body,
        media_body=media,
        stabilize=False,
        notifySubscribers=notify_subscribers,
    )

    response = _resumable_upload(request, video_path)

    video_id = response["id"]
    video_url = f"https://www.youtube.com/watch?v={video_id}"
    logger.success(f"Upload concluído: {video_url}")

    return {
        "video_id": video_id,
        "video_url": video_url,
        "title": title,
        "privacy": privacy,
        "raw": response,
    }


def _resumable_upload(
    request: googleapiclient.http.HttpRequest,
    video_path: Path,
) -> dict:
    """Executa o upload resumível com retry em erros transitórios."""
    file_size_mb = video_path.stat().st_size / 1024 / 1024
    response = None
    error = None
    retry = 0

    while response is None:
        try:
            status, response = request.next_chunk()
            if status:
                pct = int(status.progress() * 100)
                logger.info(f"Upload {pct}% ({file_size_mb:.1f} MB)")
            if response is not None:
                logger.info("Upload 100% — processando no servidor...")
        except googleapiclient.errors.HttpError as e:
            if e.resp.status in RETRIABLE_STATUS_CODES:
                error = f"Erro HTTP {e.resp.status}: {e.content}"
            else:
                raise
        except RETRIABLE_EXCEPTIONS as e:
            error = f"Erro transitório: {e}"

        if error:
            retry += 1
            if retry > MAX_RETRIES:
                raise RuntimeError(
                    f"Upload falhou após {MAX_RETRIES} tentativas. Último erro: {error}"
                )
            wait = min(2 ** retry, 64)
            logger.warning(f"Tentativa {retry}/{MAX_RETRIES}. Aguardando {wait}s... ({error})")
            time.sleep(wait)
            error = None

    return response
