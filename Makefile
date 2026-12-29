CC ?= cc
CFLAGS ?= -O3 -std=c99 -Wall -Wextra
SOURCES := nspire/main.c nspire/inference.c nspire/tokenizer.c nspire/calc.c nspire/roio.c
.PHONY: all host ndless clean test
all: host
host: build/roai
build/roai: $(SOURCES) nspire/roai.h
	mkdir -p build
	$(CC) $(CFLAGS) $(SOURCES) -lm -o $@
NDOBJ := $(patsubst nspire/%.c,build/ndless/%.o,$(SOURCES))
ndless: build/RoAI_Extreme.tns
build/ndless/%.o: nspire/%.c nspire/roai.h
	mkdir -p build/ndless
	nspire-gcc -O3 -std=c99 -Wall -Wextra -marm -DRO_NSPIRE -ffunction-sections -fdata-sections -c $< -o $@
build/RoAI_Extreme.elf: $(NDOBJ)
	nspire-ld $^ -o $@ -Wl,--nspireio,--gc-sections -lm
build/RoAI_Extreme.tns: build/RoAI_Extreme.elf
	genzehn --input $< --output build/RoAI_Extreme.zehn --name "RoAI Extreme"
	make-prg build/RoAI_Extreme.zehn $@
test: host
	python -m tests.smoke
clean:
	rm -rf build
