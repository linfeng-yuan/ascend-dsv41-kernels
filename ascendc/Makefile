# Offline build from standalone AscendC. No Python or DSL needed by make.
BISHENG ?= bisheng
ARCH ?= dav-3510
FLAGS := -fPIC --npu-arch=$(ARCH)
LIB := libdsv41_ascendc_aot.so
DESTDIR ?= ../src/dsv41_kernels
MIX := mix_t5 mix_t6 mix_t6_aux mix_t6_greedy mix_t6_aux_greedy
TRACK := track_f_head track_f_tail track_f_draft
UNITS := $(foreach n,28 32 36,$(addsuffix _aic$(n),$(MIX))) $(TRACK) $(foreach n,28 36,$(addsuffix _aic$(n),$(TRACK))) track_f_m1_20l
SOURCES := $(addprefix generated/,$(addsuffix .asc,$(UNITS)))
OBJECTS := $(patsubst generated/%.asc,build/%.o,$(SOURCES))

.PHONY: all check install clean
all: $(LIB)

build/%.o: generated/%.asc Makefile
	@mkdir -p build
	$(BISHENG) $(FLAGS) -O3 -fomit-frame-pointer -fno-exceptions -fno-math-errno -Wno-deprecated-declarations -x asc -c $< -o $@

$(LIB): $(OBJECTS) Makefile
	$(BISHENG) $(FLAGS) -shared -o $@ $(OBJECTS) -lm

check: $(LIB)
	@deps="$$(readelf -d $<)" && ! echo "$$deps" | grep -i cannbot
	@symbols="$$(nm -D $<)" && ! echo "$$symbols" | grep -i cannbot
	@test "$$(nm -D --defined-only $< | grep -c ' T dsv41_.*_v1$$')" = "$(words $(SOURCES))"
	@test "$$(nm -D --defined-only $< | grep -c ' T dsv41_.*_v1_abi$$')" = "$(words $(SOURCES))"

install: check
	install -Dm755 $(LIB) $(DESTDIR)/$(LIB)

clean:
	$(RM) $(OBJECTS) $(LIB)
