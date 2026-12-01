.DEFAULT_GOAL := help
# make help                 list everything below
#
# React apps (Vite):     make <app>   ·  make <app>-install  ·  make <app>-test  ·  make <app> <app>_PORT=5999
# Manim lectures:        make <lecture>                 render what changed, present fullscreen
#                        make <lecture> L=L3            one lesson (any part of a scene name)
#                        make <lecture> Q=-l            fast 480p preview while editing
#                        make <lecture>-html | -render | -test | -install | -clean   (-qt: auto-quality lectures)

# ------------------------------------------------------------ React apps:  name : folder : port
APPS := \
  video4:video_4/transformer-flops-app:5174 \
  video5:video_5/parallelism-app:5178 \
  video6:video_6/inference-app:5179 \
  ring:ring-attention/ring-app:5180 \
  inference:inference_engineering/scheduler-app:5181 \
  moe:moe/moe-app:5182 \
  vit:vision-audio/vit-app:5183 \
  whisper:vision-audio/whisper-app:5184 \
  float:quantization/floating_point_numbers:5185 \
  roofline:quantization/roofline-app:5186

# per-app extras
video5_ENV := VITE_TOPIC=$(NAME)
float_FLAGS := --open
roofline_FLAGS := --open

# ------------------------------------------------------------ Manim lectures:  name : folder : default quality
#   auto = the largest 16:9 frame that fits the main screen (these also get a -qt player target)
LECTURES := \
  whisper-manim:vision-audio/whisper-manim:--hd \
  mtp-manim:mtp/soft-mtp-manim:--hd \
  packing-manim:quantization/packing-manim:auto \
  float-convert-manim:quantization/float-convert-manim:auto

# ------------------------------------------------------------ templates (a new app/lecture only needs a row above)
field = $(word $2,$(subst :, ,$1))

define APP
.PHONY: $1 $1-install $1-test
$1:
	cd $2 && $($1_ENV) npm run dev -- --port $$(or $$($1_PORT),$3) $($1_FLAGS)
$1-install:
	cd $2 && npm install
$1-test:
	cd $2 && npm test
endef

# Q from the command line wins; otherwise the lecture's own default
define LECTURE
.PHONY: $1 $1-html $1-render $1-test $1-install $1-clean
$1_ARGS = $$(L) --quality=$$(if $$(filter command line environment,$$(origin Q)),$$(Q),$3)
$1:
	cd $2 && uv run python render.py $$($1_ARGS) --present
$1-html:
	cd $2 && uv run python render.py $$($1_ARGS) --html
$1-render:
	cd $2 && uv run python render.py $$($1_ARGS)
$1-test:
	cd $2 && uv run pytest -q
$1-install:
	cd $2 && uv sync
$1-clean:
	rm -rf $2/slides $2/media $2/videos
endef

define LECTURE_QT
.PHONY: $1-qt
$1-qt:
	cd $2 && uv run python render.py $$($1_ARGS) --present --qt
endef

$(foreach a,$(APPS),$(eval $(call APP,$(call field,$a,1),$(call field,$a,2),$(call field,$a,3))))
$(foreach l,$(LECTURES),$(eval $(call LECTURE,$(call field,$l,1),$(call field,$l,2),$(call field,$l,3))))
$(foreach l,$(filter %:auto,$(LECTURES)),$(eval $(call LECTURE_QT,$(call field,$l,1),$(call field,$l,2))))

.PHONY: help
help:
	@echo "React apps:";     for a in $(APPS); do n=$${a%%:*}; p=$${a##*:}; echo "  make $$n   (:$$p)"; done
	@echo "Manim lectures:"; for l in $(LECTURES); do echo "  make $${l%%:*}"; done
	@echo "Extras:  make vit-fuzz · vit-inspect · vit-drills · whisper-drills · vit-drills-validate · whisper-drills-validate"

# ------------------------------------------------------------ extras
# Bombadil property-based UI fuzzing (start `make vit` in another terminal first)
.PHONY: vit-fuzz vit-inspect
vit-fuzz:
	cd vision-audio/vit-app && npx bombadil browser test http://localhost:$(or $(vit_PORT),5183) bombadil/spec.ts \
		--time-limit=$(or $(T),3m) --output-path bombadil-out --output-path-overwrite
vit-inspect:
	cd vision-audio/vit-app && npx bombadil browser inspect bombadil-out

# PaperForge drills from vision-audio/paperforge-packs: one server lists all packs, on its own
# ports so it never talks to another PaperForge runner
.PHONY: vit-drills whisper-drills vit-drills-validate whisper-drills-validate
PAPERFORGE_DIR ?= $(HOME)/Desktop/DEV/Learning/paperforge
PACKS := $(CURDIR)/vision-audio/paperforge-packs
VALIDATE = $(PAPERFORGE_DIR)/.venv/bin/python $(PAPERFORGE_DIR)/skill/paper-drills/scripts/validate_pack.py
DRILLS_APP_PORT ?= 5175
DRILLS_RUNNER_PORT ?= 8766
vit-drills whisper-drills:
	PAPERFORGE_PACKS=$(PACKS) PAPERFORGE_APP_PORT=$(DRILLS_APP_PORT) PAPERFORGE_RUNNER_PORT=$(DRILLS_RUNNER_PORT) $(PAPERFORGE_DIR)/start.sh
vit-drills-validate:
	$(VALIDATE) $(PACKS)/vit-clip-siglip-numpy
	$(VALIDATE) $(PACKS)/llava-deepstack-numpy
whisper-drills-validate:
	$(VALIDATE) $(PACKS)/whisper
