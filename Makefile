NAME     := Gomoku
SRCS     := $(shell find src -name '*.rs') $(wildcard nets/*.bin) Cargo.toml Cargo.lock
CARGO    ?= cargo
TARGET   := target/release/$(NAME)

all: $(NAME)

# Only rebuilds (and relinks) when a source file changed.
$(NAME): $(SRCS)
	$(CARGO) build --release
	cp $(TARGET) $(NAME)

clean:
	$(CARGO) clean

fclean: clean
	rm -f $(NAME)

re: fclean all

test:
	$(CARGO) test --release

RAIJIN_URL := https://github.com/Bombatomica64/gomoku/releases/download/v0.6-r5-r6-nets/nn-gmn7-d64-k32-h128.bin
RAIJIN_BIN := nets/raijin.bin

challenge:
	@if [ ! -x "$(NAME)" ] && [ ! -x "$(TARGET)" ]; then \
		echo "Building headless Gomoku binary (no GUI deps needed)..."; \
		$(CARGO) build --release --no-default-features; \
	fi
	@level="$(LEVEL)"; level=$${level:-raijin}; \
	nn_env=""; ours_p="nn=1"; ours_name="ours-$$level"; \
	if [ "$$level" = "handcrafted" ]; then \
		ours_p="nn=0"; \
	elif [ "$$level" = "raijin" ] && [ -z "$$GOMOKU_NN" ]; then \
		if [ ! -f "$(RAIJIN_BIN)" ]; then \
			echo "Downloading Raijin (109 MB GMN7 weights) to $(RAIJIN_BIN)..."; \
			if ! curl -fL --progress-bar "$(RAIJIN_URL)" -o "$(RAIJIN_BIN).tmp" || ! mv "$(RAIJIN_BIN).tmp" "$(RAIJIN_BIN)"; then \
				rm -f "$(RAIJIN_BIN).tmp"; \
				echo "Download failed; falling back to embedded Kitsune."; \
				ours_name="ours-kitsune"; \
			fi; \
		fi; \
		if [ -f "$(RAIJIN_BIN)" ]; then nn_env="$(RAIJIN_BIN)"; fi; \
	fi; \
	opp="$(OPPONENT)"; \
	if [ -z "$$opp" ]; then \
		printf "Path/command to opponent pbrain binary: "; \
		read -r opp; \
	fi; \
	if [ -z "$$opp" ]; then \
		echo "Aborted: no opponent binary provided."; exit 1; \
	fi; \
	name="$(CHALLENGER)"; \
	if [ -z "$$name" ] && [ -z "$(OPPONENT)" ]; then \
		def=$$(basename "$${opp%% *}"); \
		printf "Opponent name [$$def]: "; \
		read -r name; \
		name=$${name:-$$def}; \
	elif [ -z "$$name" ]; then \
		name=$$(basename "$${opp%% *}"); \
	fi; \
	pairs="$(PAIRS)"; \
	if [ -z "$$pairs" ] && [ -z "$(OPPONENT)" ]; then \
		printf "Opening pairs (2 games per pair) [20]: "; \
		read -r pairs; \
		pairs=$${pairs:-20}; \
	elif [ -z "$$pairs" ]; then \
		pairs=20; \
	fi; \
	time_ms="$(TIME)"; \
	if [ -z "$$time_ms" ] && [ -z "$(OPPONENT)" ]; then \
		printf "Time per move in ms [500]: "; \
		read -r time_ms; \
		time_ms=$${time_ms:-500}; \
	elif [ -z "$$time_ms" ]; then \
		time_ms=500; \
	fi; \
	if [ -n "$$nn_env" ]; then export GOMOKU_NN="$$nn_env"; fi; \
	python3 tools/ladder/challenge.py \
		--opponent "$$opp" \
		--name "$$name" \
		--ours-name "$$ours_name" \
		--ours-p "$$ours_p" \
		--pairs "$$pairs" \
		--time "$$time_ms" \
		--out challenge-results.jsonl

.PHONY: all clean fclean re test challenge
