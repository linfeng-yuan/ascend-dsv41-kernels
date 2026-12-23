# Offline build from standalone AscendC. No Python or DSL needed by make.
BISHENG ?= bisheng
ARCH ?= dav-3510
FLAGS := -fPIC --npu-arch=$(ARCH)
LIB := libdsv41_ascendc_aot.so
DESTDIR ?= ../src/dsv41_kernels
SOURCES := $(sort $(wildcard generated/*.asc))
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
