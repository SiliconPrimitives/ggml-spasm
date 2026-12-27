LLAMA_DIR       ?= /home/noname/code/llama.cpp
SPASM_ROOT      ?= ../spasm
LLAMA_BUILD_DIR ?= $(SPASM_ROOT)/target/llama-cpu-build
SPASM_LIB_DIR   ?= $(abspath $(SPASM_ROOT)/target/release)
SPASM_CLI       ?= $(SPASM_LIB_DIR)/spasm

CC      ?= gcc
CXX     ?= g++
CFLAGS  := -O2 -std=c11 -fPIC -Wall -Wextra -Werror \
           -DGGML_BACKEND_DL -DGGML_BACKEND_SHARED -DGGML_BACKEND_BUILD \
           -I$(SPASM_ROOT)/include \
           -I$(LLAMA_DIR)/ggml/include \
           -I$(LLAMA_DIR)/ggml/src

LDFLAGS := -shared \
           -L$(SPASM_LIB_DIR) -Wl,-rpath,$(SPASM_LIB_DIR) -lspasm \
           -L$(abspath $(LLAMA_BUILD_DIR)/bin) -Wl,-rpath,$(abspath $(LLAMA_BUILD_DIR)/bin) -lggml-base -lm

SRCS     := $(sort $(wildcard src/*.c))
OBJS     := $(patsubst src/%.c,build/obj/%.o,$(SRCS))
HDRS     := $(wildcard src/*.h)
KERNELS  := $(shell find kernels \( -name '*.spasm' -o -name '*.spcl' \) | sort)
INCLUDES := $(shell find kernels -name '*.inc' | sort)
PACK     := build/kernels.sppk
TARGET   := build/libggml-spasm.so
BENCH_DEEP_CTX := build/bench_deep_ctx

.PHONY: all clean check-kernels bench-deep-ctx

all: $(TARGET)

$(PACK): $(KERNELS) $(INCLUDES) $(SPASM_CLI)
	@mkdir -p build
	$(SPASM_CLI) pack kernels -o $@

build/kernels_pack.o: kernels_pack.S $(PACK)
	@mkdir -p build
	$(CC) -c -fPIC kernels_pack.S -o $@

build/obj/%.o: src/%.c $(HDRS)
	@mkdir -p build/obj
	$(CC) $(CFLAGS) -Isrc -c $< -o $@

$(TARGET): $(OBJS) build/kernels_pack.o
	@mkdir -p build
	$(CC) $(CFLAGS) $(OBJS) build/kernels_pack.o $(LDFLAGS) -o $@

bench-deep-ctx: $(BENCH_DEEP_CTX)

$(BENCH_DEEP_CTX): tools/bench_deep_ctx.cpp
	@mkdir -p build
	$(CXX) -O2 -std=c++17 -Wall -Wextra -Wno-deprecated-declarations \
		-DBACKEND_DIR='"$(abspath $(LLAMA_BUILD_DIR)/bin)"' \
		-I$(LLAMA_DIR)/include -I$(LLAMA_DIR)/ggml/include \
		tools/bench_deep_ctx.cpp \
		-L$(abspath $(LLAMA_BUILD_DIR)/bin) -Wl,-rpath,$(abspath $(LLAMA_BUILD_DIR)/bin) \
		-lllama -lggml -lggml-base -lggml-cpu -o $@

check-kernels: $(SPASM_CLI)
	python3 tools/check_kernels.py $(SPASM_CLI) kernels

clean:
	rm -rf build
