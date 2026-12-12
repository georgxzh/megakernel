# megakernel HIP library, plain hipcc build. UNTESTED: never run (code-only phase).
#
#   make -C hip                    # build/libmegakernel.so for gfx1100 + gfx1201
#   make -C hip ARCHS="gfx1101"    # other RDNA3 parts
#   make -C hip isa                # keep the generated ISA for inspection (see hip/README.md)
#   make -C hip WAVE64=1 DEBUG=1   # wave64 build / extra device checks

HIPCC ?= hipcc
ARCHS ?= gfx1100 gfx1201
OUT   ?= ../build
WAVE64 ?= 0
DEBUG ?= 0

SRC  := src/megakernel.hip
DEPS := $(wildcard include/*.h) src/mk_host_api.inc

FLAGS := -std=c++17 -O3 -fPIC -shared -I$(CURDIR)/include -mcumode -munsafe-fp-atomics -Wall
FLAGS += $(foreach a,$(ARCHS),--offload-arch=$(a))
ifeq ($(WAVE64),1)
  FLAGS += -mwavefrontsize64 -DMK_WAVE_SIZE=64
else
  FLAGS += -mno-wavefrontsize64 -DMK_WAVE_SIZE=32
endif
ifeq ($(DEBUG),1)
  FLAGS += -DMK_DEBUG=1
endif

all: $(OUT)/libmegakernel.so

$(OUT)/libmegakernel.so: $(SRC) $(DEPS)
	mkdir -p $(OUT)
	$(HIPCC) $(FLAGS) $(SRC) -o $@

isa: $(SRC) $(DEPS)
	mkdir -p $(OUT)/isa
	cd $(OUT)/isa && $(HIPCC) $(FLAGS) -save-temps $(abspath $(SRC)) -o libmegakernel.so

clean:
	rm -rf $(OUT)/libmegakernel.so $(OUT)/isa

.PHONY: all isa clean
