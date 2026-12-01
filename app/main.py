"""
music-and-tabs — Pipeline de produção audiovisual com transcrição musical.

Uso:
    uv run main.py transcribe input/audio.wav
    uv run main.py transcribe input/audio.wav --onset 0.4 --frame 0.3
"""

import json
import sys
from pathlib import Path
from typing import Optional

import typer
from dotenv import load_dotenv
from loguru import logger
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

# ── Setup de caminhos ────────────────────────────────────────────────────────

BASE_DIR = Path(__file__).parent

# Carrega .env da raiz do app (antes de qualquer outra coisa)
load_dotenv(BASE_DIR / ".env")
CONFIG_PATH = BASE_DIR / "config" / "settings.json"

# ── Carrega settings ─────────────────────────────────────────────────────────

def load_settings() -> dict:
    if not CONFIG_PATH.exists():
        typer.echo(f"[erro] settings.json não encontrado em: {CONFIG_PATH}", err=True)
        raise typer.Exit(1)
    with open(CONFIG_PATH, encoding="utf-8") as f:
        return json.load(f)

# ── Configura loguru ─────────────────────────────────────────────────────────

def setup_logging(settings: dict) -> None:
    cfg = settings.get("logging", {})
    log_file = BASE_DIR / settings["paths"]["logs_dir"] / "app.log"
    logger.remove()
    logger.add(sys.stderr, level=cfg.get("level", "INFO"))
    logger.add(
        str(log_file),
        level=cfg.get("level", "INFO"),
        rotation=cfg.get("rotation", "10 MB"),
        retention=cfg.get("retention", "30 days"),
        encoding="utf-8",
    )

# ── CLI ──────────────────────────────────────────────────────────────────────

app = typer.Typer(
    name="music-tabs",
    help="Pipeline de transcrição musical e produção audiovisual.",
    add_completion=False,
)
console = Console()


@app.command()
def transcribe(
    audio_file: Path = typer.Argument(
        ...,
        help="Caminho para o arquivo de áudio (.wav ou .mp3)",
        exists=True,
        readable=True,
    ),
    engine: str = typer.Option(
        "muscriptor", "--engine", "-e",
        help="Engine de transcrição: 'muscriptor' (padrão) ou 'basic-pitch'",
    ),
    output_name: str = typer.Option(
        None, "--output-name", "-n",
        help="Nome base dos arquivos de saída (sem extensão). Padrão: nome do áudio.",
    ),
    # ── Opções MuScriptor ────────────────────────────────────────────────────
    model_size: str = typer.Option(
        None, "--model",
        help="[muscriptor] Tamanho do modelo: 'small', 'medium' ou 'large'",
    ),
    device: str = typer.Option(
        None, "--device",
        help="[muscriptor] Dispositivo: 'cpu', 'cuda', 'mps'. Padrão: automático",
    ),
    instruments: str = typer.Option(
        None, "--instruments",
        help="[muscriptor] Instrumentos separados por vírgula, ex: 'guitar,piano'. Padrão: automático",
    ),
    # ── Opções Basic Pitch ───────────────────────────────────────────────────
    onset: float = typer.Option(None, "--onset", "-o", help="[basic-pitch] Onset threshold (0-1)"),
    frame: float = typer.Option(None, "--frame", "-f", help="[basic-pitch] Frame threshold (0-1)"),
    min_freq: float = typer.Option(None, "--min-freq", help="[basic-pitch] Frequência mínima em Hz"),
    max_freq: float = typer.Option(None, "--max-freq", help="[basic-pitch] Frequência máxima em Hz"),
    min_note_len: int = typer.Option(None, "--min-note-len", help="[basic-pitch] Duração mínima de nota em ms"),
    no_melodia: bool = typer.Option(False, "--no-melodia", help="[basic-pitch] Desativa o melodia trick"),
) -> None:
    """Transcreve um arquivo de áudio e gera MIDI.

    Engine padrão: muscriptor (requer autenticação no HuggingFace).
    Use --engine basic-pitch para o engine alternativo sem autenticação.
    """
    settings = load_settings()
    setup_logging(settings)

    stem = output_name if output_name else audio_file.stem

    if engine not in ("muscriptor", "basic-pitch"):
        console.print(f"[red]Engine inválido: '{engine}'. Use 'muscriptor' ou 'basic-pitch'.[/red]")
        raise typer.Exit(1)

    # ── MuScriptor ───────────────────────────────────────────────────────────
    if engine == "muscriptor":
        musc_cfg = settings.get("muscriptor", {})
        size = model_size or musc_cfg.get("model_size", "small")
        dev  = device     or musc_cfg.get("device", None)
        instr_list = [i.strip() for i in instruments.split(",")] if instruments else None

        console.print(Panel.fit(
            f"[bold cyan]Transcrevendo:[/bold cyan] {audio_file.name}  →  [green]{stem}[/green]\n"
            f"engine=[bold]muscriptor[/bold]  model={size}  device={dev or 'auto'}"
            + (f"  instruments={','.join(instr_list)}" if instr_list else ""),
            title="music-and-tabs",
        ))

        from modules.audio_processing.transcription_muscriptor import transcribe as run_muscriptor

        try:
            result = run_muscriptor(
                audio_path=audio_file,
                output_midi_dir=BASE_DIR / settings["paths"]["output_midi"],
                output_stem=stem,
                model_size=size,
                device=dev,
                instruments=instr_list,
            )
        except RuntimeError as e:
            console.print(f"[red]{e}[/red]")
            raise typer.Exit(1)

        table = Table(title="Resultado da Transcrição (MuScriptor)", show_header=True)
        table.add_column("Campo", style="cyan")
        table.add_column("Valor", style="green")
        table.add_row("Engine", f"MuScriptor ({result['model_size']})")
        table.add_row("MIDI", result["midi_path"])
        console.print(table)

    # ── Basic Pitch ──────────────────────────────────────────────────────────
    else:
        audio_cfg = settings["audio"]
        paths     = settings["paths"]

        onset_threshold   = onset        if onset        is not None else audio_cfg["onset_threshold"]
        frame_threshold   = frame        if frame        is not None else audio_cfg["frame_threshold"]
        minimum_frequency = min_freq     if min_freq     is not None else audio_cfg["minimum_frequency"]
        maximum_frequency = max_freq     if max_freq     is not None else audio_cfg["maximum_frequency"]
        min_note_length   = min_note_len if min_note_len is not None else audio_cfg["minimum_note_length"]
        melodia           = not no_melodia and audio_cfg["melodia_trick"]

        console.print(Panel.fit(
            f"[bold cyan]Transcrevendo:[/bold cyan] {audio_file.name}  →  [green]{stem}[/green]\n"
            f"engine=[bold]basic-pitch[/bold]  onset={onset_threshold}  frame={frame_threshold}  "
            f"freq=[{minimum_frequency}, {maximum_frequency}] Hz",
            title="music-and-tabs",
        ))

        from modules.audio_processing.transcription import transcribe as run_basic_pitch

        result = run_basic_pitch(
            audio_path=audio_file,
            output_midi_dir=BASE_DIR / paths["output_midi"],
            output_notes_dir=BASE_DIR / paths["output_notes"],
            output_stem=stem,
            onset_threshold=onset_threshold,
            frame_threshold=frame_threshold,
            minimum_note_length=min_note_length,
            minimum_frequency=minimum_frequency,
            maximum_frequency=maximum_frequency,
            melodia_trick=melodia,
        )

        table = Table(title="Resultado da Transcrição (Basic Pitch)", show_header=True)
        table.add_column("Campo", style="cyan")
        table.add_column("Valor", style="green")
        table.add_row("Engine", "Basic Pitch")
        table.add_row("Notas detectadas", str(result["note_count"]))
        table.add_row("MIDI", result["midi_path"])
        table.add_row("JSON de notas", result["notes_path"])
        console.print(table)


@app.command()
def chords(
    audio_file: Path = typer.Argument(
        ...,
        help="Caminho para o arquivo de áudio (.wav ou .mp3)",
        exists=True,
        readable=True,
    ),
    output_name: str = typer.Option(
        None, "--output-name", "-n",
        help="Nome base do arquivo de saída (sem extensão). Padrão: nome do áudio.",
    ),
    hop: int = typer.Option(None, "--hop", help="Hop length (default 4096)"),
    min_dur: float = typer.Option(None, "--min-dur", help="Duração mínima de segmento em s (default 0.5)"),
) -> None:
    """Detecta acordes no áudio e gera JSON com sequência de acordes."""
    settings = load_settings()
    setup_logging(settings)

    paths = settings["paths"]
    chord_cfg = settings.get("chords", {})

    hop_length = hop if hop is not None else chord_cfg.get("hop_length", 4096)
    min_segment = min_dur if min_dur is not None else chord_cfg.get("min_segment_duration", 0.5)

    stem = output_name if output_name else audio_file.stem

    console.print(Panel.fit(
        f"[bold cyan]Detectando acordes:[/bold cyan] {audio_file.name}  →  [green]{stem}[/green]\n"
        f"hop={hop_length}  min_seg={min_segment}s",
        title="music-and-tabs",
    ))

    from modules.audio_processing.chord_detection import detect_and_export

    result = detect_and_export(
        audio_path=audio_file,
        output_dir=BASE_DIR / "output" / "chords",
        output_stem=stem,
        hop_length=hop_length,
        min_segment_duration=min_segment,
    )

    table = Table(title="Resultado da Detecção de Acordes", show_header=True)
    table.add_column("Campo", style="cyan")
    table.add_column("Valor", style="green")
    table.add_row("Segmentos", str(result["chord_count"]))
    table.add_row("Acordes únicos", ", ".join(result["unique_chords"]))
    table.add_row("JSON", result["chords_path"])
    table.add_row("MIDI", result["midi_path"])
    console.print(table)

    # Prévia da sequência
    preview = Table(title="Sequência de Acordes (primeiros 15)", show_header=True)
    preview.add_column("Início", style="cyan", justify="right")
    preview.add_column("Fim", style="cyan", justify="right")
    preview.add_column("Acorde", style="bold green")
    preview.add_column("Conf.", style="yellow", justify="right")
    for seg in result["segments"][:15]:
        preview.add_row(
            f"{seg['start_time']:.2f}s",
            f"{seg['end_time']:.2f}s",
            seg["chord"],
            f"{seg['confidence']:.2f}",
        )
    console.print(preview)


@app.command()
def tablature(
    midi_file: Path = typer.Argument(
        ...,
        help="Caminho para o arquivo MIDI (.mid)",
        exists=True,
        readable=True,
    ),
    output_name: str = typer.Option(
        None, "--output-name", "-n",
        help="Nome base dos arquivos de saída. Padrão: nome do MIDI.",
    ),
    formats: str = typer.Option(
        "pdf,png,musicxml", "--formats",
        help="Formatos separados por vírgula: pdf, png, musicxml",
    ),
    mode: str = typer.Option(
        "tab", "--mode", "-m",
        help="'tab' (tablatura de violão, padrão) ou 'score' (partitura padrão)",
    ),
) -> None:
    """Gera tablatura ou partitura (PDF, PNG, MusicXML) a partir de um arquivo MIDI via MuseScore."""
    settings = load_settings()
    setup_logging(settings)

    stem        = output_name if output_name else midi_file.stem
    fmt_list    = [f.strip() for f in formats.split(",")]
    output_dir  = BASE_DIR / settings["paths"]["output_tablatures"]

    if mode not in ("tab", "score"):
        console.print(f"[red]Mode inválido: '{mode}'. Use 'tab' ou 'score'.[/red]")
        raise typer.Exit(1)

    # No modo tab, musicxml não é formato de saída final e PNGs paginados
    # não são usados — só o scroll PNG gerado a seguir importa
    if mode == "tab":
        fmt_list = ["pdf"]  # PNG paginado removido; scroll gerado separadamente

    console.print(Panel.fit(
        f"[bold cyan]Gerando tablatura:[/bold cyan] {midi_file.name}  →  [green]{stem}[/green]\n"
        f"mode={mode}  formatos={', '.join(fmt_list)}",
        title="music-and-tabs",
    ))

    from modules.tablature.generator import generate

    try:
        result = generate(
            midi_path=midi_file,
            output_dir=output_dir,
            output_stem=stem,
            formats=fmt_list,
            mode=mode,
        )
    except RuntimeError as e:
        console.print(f"[red]{e}[/red]")
        raise typer.Exit(1)

    # No modo tab, gera automaticamente o PNG de rolo para o comando render
    if mode == "tab" and "mscz_tab" in result:
        from modules.tablature.guitar_tab import generate_scroll_png

        scroll_path = output_dir / f"{stem}_scroll.png"
        try:
            generate_scroll_png(
                mscz_path=result["mscz_tab"],
                output_path=scroll_path,
            )
            result["scroll_png"] = str(scroll_path)
        except RuntimeError as e:
            console.print(f"[yellow]Aviso: PNG de rolo não gerado: {e}[/yellow]")

    table = Table(title="Resultado — Tablatura", show_header=True)
    table.add_column("Formato", style="cyan")
    table.add_column("Arquivo(s)", style="green")

    if "pdf" in result:
        table.add_row("PDF", result["pdf"])
    if "musicxml" in result:
        table.add_row("MusicXML", result["musicxml"])
    if "png" in result and mode != "tab":
        pages = result["png"]
        table.add_row("PNG", f"{len(pages)} página(s)")
        for p in pages:
            table.add_row("", p)
    if "scroll_png" in result:
        table.add_row("PNG Rolo", result["scroll_png"])

    console.print(table)


@app.command()
def render(
    video_file: Path = typer.Argument(
        ..., help="Vídeo de entrada (.MTS/.mp4)", exists=True, readable=True,
    ),
    midi_file: Path = typer.Argument(
        ..., help="MIDI de referência para sincronização (.mid)", exists=True, readable=True,
    ),
    scroll_png: Path = typer.Argument(
        ..., help="PNG de rolo da tablatura (linha única longa)", exists=True, readable=True,
    ),
    audio_file: Optional[Path] = typer.Option(
        None, "--audio", "-a",
        help="Áudio externo (.wav/.mp3) para detecção automática de offset. "
             "Se não fornecido e --offset=0, o offset é zero.",
        exists=True, readable=True,
    ),
    output_name: str = typer.Option(
        None, "--output-name", "-n",
        help="Nome do arquivo de saída (sem extensão). Padrão: <video>_scroll.",
    ),
    tab_height: float = typer.Option(
        0.22, "--tab-height", help="Fração da altura total para o rodapé (0.1–0.4)",
    ),
    alpha: float = typer.Option(
        0.88, "--alpha", help="Opacidade da tablatura (0=transparente, 1=opaco)",
    ),
    offset: float = typer.Option(
        None, "--offset",
        help="Offset manual em segundos (sobrepõe detecção automática).",
    ),
    fast: bool = typer.Option(
        False, "--fast",
        help="Render rápido para validação: 50% resolução, CRF 35, ultrafast. ~5x mais rápido.",
    ),
) -> None:
    """Renderiza vídeo com scroll contínuo da tablatura no rodapé.

    Se --audio for fornecido, detecta o offset automaticamente via cross-correlation
    entre o áudio externo e a trilha do vídeo.
    Use --offset para forçar um valor específico e pular a detecção.
    Use --fast para render rápido durante validação visual.
    """
    settings = load_settings()
    setup_logging(settings)

    stem        = output_name if output_name else f"{video_file.stem}_scroll"
    output_dir  = BASE_DIR / "output" / "video"
    output_path = output_dir / f"{stem}.mp4"

    # ── Resolve offset ────────────────────────────────────────────────────────
    final_offset: float

    if offset is not None:
        # Valor explícito tem prioridade absoluta
        final_offset = offset
        offset_source = f"manual ({offset:.3f}s)"
    elif audio_file is not None:
        # Detecta automaticamente via cross-correlation
        from modules.video_processing.sync import detect_offset
        console.print(f"[cyan]Detectando offset:[/cyan] comparando '{audio_file.name}' com '{video_file.name}'...")
        try:
            final_offset = detect_offset(audio_file, video_file)
        except Exception as e:
            console.print(f"[red]Falha na detecção de offset: {e}[/red]")
            raise typer.Exit(1)
        offset_source = f"automático ({final_offset:.3f}s)"
    else:
        final_offset = 0.0
        offset_source = "nenhum (0.0s)"

    import pretty_midi
    mid = pretty_midi.PrettyMIDI(str(midi_file))
    midi_duration = mid.get_end_time()

    console.print(Panel.fit(
        f"[bold cyan]Renderizando:[/bold cyan] {video_file.name}  →  [green]{stem}.mp4[/green]\n"
        f"scroll: {scroll_png.name}  |  "
        f"rodapé={int(tab_height*100)}%  alpha={alpha}  |  "
        f"música: {midi_duration:.1f}s  |  offset: {offset_source}"
        + ("  |  [yellow]FAST MODE[/yellow]" if fast else ""),
        title="music-and-tabs",
    ))

    from modules.video_processing.overlay import render as run_render

    try:
        result = run_render(
            video_path=video_file,
            scroll_png_path=scroll_png,
            output_path=output_path,
            midi_path=midi_file,
            tab_height_ratio=tab_height,
            alpha=alpha,
            video_offset=final_offset,
            audio_path=audio_file,
            fast=fast,
        )
    except RuntimeError as e:
        console.print(f"[red]{e}[/red]")
        raise typer.Exit(1)

    size_mb = Path(result).stat().st_size / 1024 / 1024
    table = Table(title="Vídeo Renderizado", show_header=True)
    table.add_column("Campo", style="cyan")
    table.add_column("Valor", style="green")
    table.add_row("Arquivo", result)
    table.add_row("Tamanho", f"{size_mb:.1f} MB")
    table.add_row("Offset usado", offset_source)
    console.print(table)


@app.command()
def publish(
    video_file: Path = typer.Argument(
        ..., help="Vídeo a publicar (.mp4)", exists=True, readable=True,
    ),
    title: Optional[str] = typer.Option(
        None, "--title", "-t",
        help="Título do vídeo (max 100 chars). Padrão: derivado do nome do arquivo.",
    ),
    description: Optional[str] = typer.Option(
        None, "--description", "-d",
        help="Descrição do vídeo (max 5000 chars). Padrão: template do settings.json.",
    ),
    tags_str: Optional[str] = typer.Option(
        None, "--tags",
        help="Tags separadas por vírgula. Ex: 'violão,tab,música'. Padrão: automático.",
    ),
    privacy: str = typer.Option(
        None, "--privacy", "-p",
        help="Visibilidade: 'private' (padrão), 'unlisted' ou 'public'.",
    ),
    category: Optional[str] = typer.Option(
        None, "--category", "-c",
        help="Categoria: 'music', 'education', 'entertainment', etc. Padrão do settings.json.",
    ),
    client_secret: Optional[Path] = typer.Option(
        None, "--client-secret",
        help="Arquivo JSON de credenciais OAuth2 (Google Cloud Console). "
             "Padrão: variável de ambiente YOUTUBE_CLIENT_SECRET.",
    ),
    notify: bool = typer.Option(
        False, "--notify",
        help="Notifica inscritos do canal após publicação.",
    ),
) -> None:
    """Publica um vídeo no YouTube via YouTube Data API v3.

    Na primeira execução, abre o navegador para autorizar o acesso à conta Google.
    O token é salvo localmente para reutilização nas próximas execuções.

    Exemplo:
        uv run main.py publish output/video/conversa_scroll.mp4
        uv run main.py publish output/video/conversa_scroll.mp4 --privacy unlisted
        uv run main.py publish output/video/conversa_scroll.mp4 --title "Minha Música"
    """
    settings = load_settings()
    setup_logging(settings)

    from modules.metadata.generator import generate as gen_metadata
    from modules.publishing.youtube import upload

    yt_cfg: dict = settings.get("youtube", {})

    # Resolve valores com prioridade: CLI > settings.json > default
    final_privacy = privacy or yt_cfg.get("default_privacy", "private")
    final_category = category or yt_cfg.get("category", "music")
    tags_list = [t.strip() for t in tags_str.split(",")] if tags_str else None

    # Gera metadados (parâmetros explícitos sobrepõem derivação automática)
    metadata = gen_metadata(
        video_path=video_file,
        title=title,
        description=description,
        tags=tags_list,
        settings=settings,
    )

    # CLI override de privacy/category após gen_metadata
    metadata["privacy"] = final_privacy
    metadata["category"] = final_category

    console.print(Panel.fit(
        f"[bold cyan]Publicando no YouTube:[/bold cyan] {video_file.name}\n"
        f"título: [green]{metadata['title']}[/green]\n"
        f"privacy=[bold]{metadata['privacy']}[/bold]  "
        f"category={metadata['category']}  "
        f"tags={len(metadata['tags'])} tags",
        title="music-and-tabs",
    ))

    try:
        result = upload(
            video_path=video_file,
            title=metadata["title"],
            description=metadata["description"],
            tags=metadata["tags"],
            category=metadata["category"],
            privacy=metadata["privacy"],
            client_secret_file=client_secret,
            notify_subscribers=notify,
        )
    except FileNotFoundError as e:
        console.print(f"[red]{e}[/red]")
        raise typer.Exit(1)
    except ValueError as e:
        console.print(f"[red]{e}[/red]")
        raise typer.Exit(1)
    except RuntimeError as e:
        console.print(f"[red]{e}[/red]")
        raise typer.Exit(1)

    table = Table(title="Vídeo Publicado no YouTube", show_header=True)
    table.add_column("Campo", style="cyan")
    table.add_column("Valor", style="green")
    table.add_row("Video ID", result["video_id"])
    table.add_row("URL", result["video_url"])
    table.add_row("Título", result["title"])
    table.add_row("Privacidade", result["privacy"])
    console.print(table)


if __name__ == "__main__":
    app()

