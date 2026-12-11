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

.PHONY: all clean fclean re test
