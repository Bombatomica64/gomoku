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

challenge:
	@if [ ! -x "$(NAME)" ] && [ ! -x "$(TARGET)" ]; then \
		echo "Building headless Gomoku binary (no GUI deps needed)..."; \
		$(CARGO) build --release --no-default-features; \
	fi
	@opp="$(OPPONENT)"; \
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
	python3 tools/ladder/challenge.py \
		--opponent "$$opp" \
		--name "$$name" \
		--pairs "$$pairs" \
		--time "$$time_ms" \
		--out challenge-results.jsonl

.PHONY: all clean fclean re test challenge
