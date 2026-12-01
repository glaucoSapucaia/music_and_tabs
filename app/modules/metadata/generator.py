"""
Gerador de metadados para publicação no YouTube.

A geração é baseada no nome do arquivo de vídeo e em configurações opcionais
fornecidas via settings.json (seção 'youtube.metadata_defaults').

Exemplo de saída:
    {
        "title": "Conversa — Tablatura com Scroll | Violão",
        "description": "...",
        "tags": ["tablatura", "violão", "guitar tab", "conversa", ...],
    }
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Optional


# ── Helpers ───────────────────────────────────────────────────────────────────

def _slugify_to_title(stem: str) -> str:
    """Converte nome de arquivo em título legível.

    'conversa_scroll'  → 'Conversa Scroll'
    'my-great-song_v2' → 'My Great Song V2'
    """
    cleaned = re.sub(r"[_\-]+", " ", stem).strip()
    return cleaned.title()


def _build_tags(
    video_stem: str,
    extra_tags: list[str],
    base_tags: list[str],
) -> list[str]:
    """Monta lista de tags deduplicada, case-insensitive."""
    seen: set[str] = set()
    tags: list[str] = []

    def _add(tag: str) -> None:
        norm = tag.strip().lower()
        if norm and norm not in seen:
            seen.add(norm)
            tags.append(tag.strip())

    # Tags derivadas do nome do arquivo
    for part in re.split(r"[_\-\s]+", video_stem):
        if len(part) > 1:
            _add(part)

    # Tags base do projeto (vêm de settings.json)
    for tag in base_tags:
        _add(tag)

    # Tags extras passadas pelo usuário
    for tag in extra_tags:
        _add(tag)

    return tags


# ── Interface pública ─────────────────────────────────────────────────────────

def generate(
    video_path: Path,
    *,
    title: Optional[str] = None,
    description: Optional[str] = None,
    tags: Optional[list[str]] = None,
    settings: Optional[dict] = None,
) -> dict:
    """Gera metadados para publicação no YouTube.

    Parâmetros explícitos (title, description, tags) têm prioridade sobre
    os valores derivados automaticamente. Settings é o dict carregado de
    config/settings.json.

    Returns:
        dict com chaves 'title', 'description', 'tags', 'category', 'privacy'.
    """
    video_path = Path(video_path)
    stem = video_path.stem

    # Carrega defaults do settings.json
    yt_cfg: dict = {}
    meta_defaults: dict = {}
    if settings:
        yt_cfg = settings.get("youtube", {})
        meta_defaults = yt_cfg.get("metadata_defaults", {})

    # ── Título ────────────────────────────────────────────────────────────────
    if title:
        final_title = title
    else:
        base = meta_defaults.get("title_template", "{name} — Tablatura com Scroll | Violão")
        name = _slugify_to_title(stem)
        final_title = base.format(name=name)

    # ── Descrição ─────────────────────────────────────────────────────────────
    if description:
        final_description = description
    else:
        name = _slugify_to_title(stem)
        default_desc = meta_defaults.get(
            "description_template",
            (
                "Vídeo gerado automaticamente com tablatura scrolling sincronizada.\n\n"
                "🎸 Música: {name}\n\n"
                "Pipeline de produção audiovisual com transcrição musical automática.\n"
                "GitHub: https://github.com/glauc/music_and_tabs\n\n"
                "#tablatura #violão #guitartab #musicautomation"
            ),
        )
        final_description = default_desc.format(name=name)

    # ── Tags ──────────────────────────────────────────────────────────────────
    if tags:
        final_tags = tags
    else:
        base_tags: list[str] = meta_defaults.get(
            "base_tags",
            [
                "tablatura",
                "violão",
                "guitar tab",
                "tab",
                "guitar",
                "music",
                "scroll tab",
                "transcrição musical",
                "music automation",
            ],
        )
        final_tags = _build_tags(stem, extra_tags=[], base_tags=base_tags)

    # ── Categoria e privacidade ───────────────────────────────────────────────
    category = yt_cfg.get("category", "music")
    privacy = yt_cfg.get("default_privacy", "private")

    return {
        "title": final_title[:100],
        "description": final_description[:5000],
        "tags": final_tags,
        "category": category,
        "privacy": privacy,
    }
