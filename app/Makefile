# =============================================================================
# music-and-tabs — Pipeline de produção audiovisual
# =============================================================================
#
# USO RÁPIDO
#   make                    # executa o pipeline completo (transcribe→tab→render→publish→purge)
#   make pipeline           # mesmo que acima, explícito
#   make transcribe         # só gera o MIDI
#   make tab                # só gera PDF + PNG da tablatura
#   make render             # só monta o vídeo com scroll
#   make publish            # só faz o deploy no YouTube
#   make purge              # remove input + output do stem atual
#   make clean              # remove só os arquivos gerados (mantém input)
#   make clean-all          # remove tudo em output/ (todos os stems)
#
# SOBRESCRITA DE VARIÁVEIS
#   make pipeline PRIVACY=public
#   make pipeline ENGINE=basic-pitch
#   make render   TAB_HEIGHT=0.30 ALPHA=0.9
#   make transcribe STEM=minha_musica
#
# DETECÇÃO AUTOMÁTICA DE ARQUIVOS
#   O Makefile detecta o primeiro .wav em input/ como áudio e o primeiro
#   .mp4/.MTS/.mts/.mov em input/ como vídeo.
#   Para forçar arquivos específicos:
#   make pipeline AUDIO=input/meu_audio.wav VIDEO=input/meu_video.MTS
#
# =============================================================================

# ── Configuração ──────────────────────────────────────────────────────────────

SHELL := /bin/bash
.DEFAULT_GOAL := pipeline

# Runner (uv mantém o venv isolado)
UV := uv run

# ── Detecção automática de entrada ───────────────────────────────────────────
# Pega o primeiro arquivo encontrado de cada tipo; override via variável de ambiente

AUDIO ?= $(firstword $(wildcard input/*.wav input/*.mp3))
VIDEO ?= $(firstword $(wildcard input/*.MTS input/*.mts input/*.mp4 input/*.mov))

# Nome base derivado do áudio (ex: "conversa" a partir de "input/conversa.wav")
STEM  ?= $(basename $(notdir $(AUDIO)))

# ── Caminhos de saída ─────────────────────────────────────────────────────────

MIDI        := output/midi/$(STEM).mid
TAB_PDF     := output/tablatures/$(STEM)_tab.pdf
TAB_PNG     := output/tablatures/$(STEM)_tab_scroll.png
VIDEO_OUT   := output/video/$(STEM)_scroll.mp4

# ── Parâmetros configuráveis ──────────────────────────────────────────────────

ENGINE      ?= muscriptor   # muscriptor | basic-pitch
TAB_HEIGHT  ?= 0.22
ALPHA       ?= 0.88
OFFSET      ?=              # vazio = detecção automática
PRIVACY     ?= private      # private | unlisted | public
FAST        ?=              # vazio = qualidade final; qualquer valor = modo rápido

# =============================================================================
# Alvos principais
# =============================================================================

.PHONY: pipeline transcribe tab render publish clean clean-all purge help check-inputs

## pipeline: executa o fluxo completo (padrão)
pipeline: check-inputs transcribe tab render publish
	@echo ""
	@echo "✅  Pipeline concluído."
	@echo "    Vídeo : $(VIDEO_OUT)"

## transcribe: converte áudio em MIDI
transcribe: check-inputs $(MIDI)

$(MIDI): $(AUDIO)
	@echo "▶  [1/4] Transcrevendo $(AUDIO) → $(MIDI)"
	$(UV) main.py transcribe $(AUDIO) \
		--engine $(ENGINE) \
		--output-name $(STEM)

## tab: gera PDF e PNG da tablatura a partir do MIDI
tab: $(MIDI) $(TAB_PDF)

$(TAB_PDF): $(MIDI)
	@echo "▶  [2/4] Gerando tablatura → $(TAB_PDF) + $(TAB_PNG)"
	$(UV) main.py tablature $(MIDI) \
		--output-name $(STEM)_tab \
		--formats pdf \
		--mode tab

# O PNG de scroll tem nome diferente do PDF — depende do TAB_PDF para garantir ordem
$(TAB_PNG): $(TAB_PDF)

## render: monta o vídeo com scroll da tablatura
render: $(TAB_PNG) $(VIDEO_OUT)

$(VIDEO_OUT): $(VIDEO) $(MIDI) $(TAB_PNG)
	@echo "▶  [3/4] Renderizando vídeo → $(VIDEO_OUT)"
	$(UV) main.py render $(VIDEO) $(MIDI) $(TAB_PNG) \
		--audio $(AUDIO) \
		--output-name $(STEM)_scroll \
		--tab-height $(TAB_HEIGHT) \
		--alpha $(ALPHA) \
		$(if $(OFFSET),--offset $(OFFSET),) \
		$(if $(FAST),--fast,)

## publish: faz o deploy no YouTube
publish: $(VIDEO_OUT)
	@echo "▶  [4/4] Publicando no YouTube (privacy=$(PRIVACY))..."
	$(UV) main.py publish $(VIDEO_OUT) \
		--privacy $(PRIVACY)

# =============================================================================
# Utilitários
# =============================================================================

## check-inputs: valida que os arquivos de entrada foram encontrados
check-inputs:
	@if [ -z "$(AUDIO)" ]; then \
		echo ""; \
		echo "❌  Nenhum arquivo de áudio encontrado em input/"; \
		echo "    Coloque um .wav ou .mp3 em app/input/ ou passe AUDIO=caminho"; \
		echo ""; \
		exit 1; \
	fi
	@if [ -z "$(VIDEO)" ]; then \
		echo ""; \
		echo "❌  Nenhum arquivo de vídeo encontrado em input/"; \
		echo "    Coloque um .MTS, .mp4 ou .mov em app/input/ ou passe VIDEO=caminho"; \
		echo ""; \
		exit 1; \
	fi
	@echo "🎵  Áudio  : $(AUDIO)"
	@echo "🎬  Vídeo  : $(VIDEO)"
	@echo "📂  Stem   : $(STEM)"
	@echo ""

## clean: remove os arquivos gerados do stem atual
clean:
	@echo "🗑   Removendo arquivos gerados (stem: $(STEM))..."
	rm -f output/midi/$(STEM).mid
	rm -f output/tablatures/$(STEM)_tab.pdf
	rm -f output/tablatures/$(STEM)_tab_scroll.png
	rm -f output/tablatures/$(STEM)_tab-*.png
	rm -f output/tablatures/$(STEM)_tab.mscz
	rm -f output/video/$(STEM)_scroll.mp4
	@echo "    Feito."

## clean-all: remove TUDO em output (todos os stems)
clean-all:
	@echo "🗑   Removendo todos os arquivos de output..."
	find output/ -type f ! -name '.gitkeep' -delete
	@echo "    Feito."

## purge: limpeza total — input + output do stem atual (chamado automaticamente pelo pipeline)
purge:
	@echo "🧹  Limpando resíduos do stem '$(STEM)'..."
	@# Arquivos de entrada originais
	rm -f $(AUDIO)
	rm -f $(VIDEO)
	@# Arquivos intermediários e finais gerados
	rm -f output/midi/$(STEM).mid
	rm -f output/tablatures/$(STEM)_tab.pdf
	rm -f output/tablatures/$(STEM)_tab_scroll.png
	rm -f output/tablatures/$(STEM)_tab-*.png
	rm -f output/tablatures/$(STEM)_tab.mscz
	rm -f output/notes/$(STEM).json
	rm -f output/chords/$(STEM)*.json
	rm -f output/chords/$(STEM)*.mid
	rm -f output/video/$(STEM)_tab.mp4
	rm -f output/video/$(STEM)_scroll.mp4
	@echo "    Input e output removidos."

## help: lista todos os alvos disponíveis
help:
	@echo ""
	@echo "music-and-tabs — Makefile"
	@echo ""
	@grep -E '^## ' Makefile | sed 's/## /  make /' | column -t -s ':'
	@echo ""
	@echo "Variáveis configuráveis:"
	@echo "  AUDIO       arquivo de áudio    (default: primeiro .wav/.mp3 em input/)"
	@echo "  VIDEO       arquivo de vídeo    (default: primeiro .MTS/.mp4/.mov em input/)"
	@echo "  STEM        nome base de saída  (default: derivado do AUDIO)"
	@echo "  ENGINE      muscriptor | basic-pitch  (default: muscriptor)"
	@echo "  TAB_HEIGHT  altura do rodapé de tab   (default: 0.22)"
	@echo "  ALPHA       opacidade da tab           (default: 0.88)"
	@echo "  OFFSET      offset de sync em s        (default: 0.0)"
	@echo "  PRIVACY     private | unlisted | public (default: private)"
	@echo ""
