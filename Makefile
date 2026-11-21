# pianny - physical-model grand piano.  `make` builds bin/render, bin/analyze, bin/piano_live.
CC       ?= cc
CFLAGS   ?= -std=c11 -O3 -march=native -Wall -Wextra -Wno-unused-parameter -Wno-misleading-indentation
# the synthesis engine tolerates reassociated float math (lets the mode loops vectorise); the analysis code stays strict IEEE
ENGFLAGS ?= -funsafe-math-optimizations -fno-math-errno -fno-trapping-math -ffp-contract=fast
LDLIBS   = -lm
BIN      = bin
OBJ      = build
WGPUDIR  = third_party/wgpu
HAVE_GPU = $(wildcard $(WGPUDIR)/lib/libwgpu_native.a)
GPUFLAGS = -I$(WGPUDIR)/include -I$(OBJ)
GPULIBS  = $(WGPUDIR)/lib/libwgpu_native.a -framework Metal -framework QuartzCore -framework Cocoa -framework IOKit -framework CoreFoundation -lobjc
GLFWF    = $(shell pkg-config --cflags glfw3 2>/dev/null)
GLFWL    = $(shell pkg-config --libs glfw3 2>/dev/null)
AUDIOFW  = -framework AudioToolbox -framework CoreMIDI -framework CoreFoundation -framework CoreAudio

all: $(BIN)/analyze $(BIN)/render $(BIN)/piano_live $(BIN)/airtest $(if $(HAVE_GPU),$(BIN)/airgpu_test) $(if $(and $(HAVE_GPU),$(GLFWL)),$(BIN)/piano_kbd)

$(BIN)/airtest: tools/airtest.c $(OBJ)/air.o src/air.h | $(BIN)
	$(CC) $(CFLAGS) -o $@ tools/airtest.c $(OBJ)/air.o $(LDLIBS) -pthread

$(BIN) $(OBJ):
	mkdir -p $@

PIANO_GPUF = $(if $(HAVE_GPU),-DPIANO_GPU $(GPUFLAGS))
GPU_OBJ = $(if $(HAVE_GPU),$(OBJ)/airgpu.o)
GPU_LINK = $(if $(HAVE_GPU),$(GPULIBS))

$(OBJ)/piano.o: src/piano.c src/piano.h src/voicing.def src/air.h src/conv.h src/room.h $(if $(HAVE_GPU),src/airgpu.h) | $(OBJ)
	$(CC) $(CFLAGS) $(ENGFLAGS) $(PIANO_GPUF) -c -o $@ src/piano.c

$(OBJ)/conv.o: src/conv.c src/conv.h | $(OBJ)
	$(CC) $(CFLAGS) $(ENGFLAGS) -c -o $@ src/conv.c

$(OBJ)/room.o: src/room.c src/room.h src/fft.h | $(OBJ)
	$(CC) $(CFLAGS) -c -o $@ src/room.c

$(OBJ)/air.o: src/air.c src/air.h src/air_internal.h | $(OBJ)
	$(CC) $(CFLAGS) $(ENGFLAGS) -pthread -c -o $@ src/air.c

$(OBJ)/%.o: src/%.c | $(OBJ)
	$(CC) $(CFLAGS) -c -o $@ $<

$(BIN)/analyze: tools/analyze.c $(OBJ)/analysis.o $(OBJ)/audioio.o $(OBJ)/fft.o $(OBJ)/pngw.o src/analysis.h | $(BIN)
	$(CC) $(CFLAGS) -o $@ tools/analyze.c $(OBJ)/analysis.o $(OBJ)/audioio.o $(OBJ)/fft.o $(OBJ)/pngw.o $(LDLIBS)

$(BIN)/render: tools/render.c $(OBJ)/piano.o $(OBJ)/conv.o $(OBJ)/room.o $(OBJ)/fft.o $(OBJ)/air.o $(GPU_OBJ) $(OBJ)/pngw.o $(OBJ)/audioio.o src/piano.h | $(BIN)
	$(CC) $(CFLAGS) -o $@ tools/render.c $(OBJ)/piano.o $(OBJ)/conv.o $(OBJ)/room.o $(OBJ)/fft.o $(OBJ)/air.o $(GPU_OBJ) $(OBJ)/pngw.o $(OBJ)/audioio.o $(LDLIBS) -pthread $(GPU_LINK)

ENGINE_OBJ = $(OBJ)/piano.o $(OBJ)/conv.o $(OBJ)/room.o $(OBJ)/fft.o $(OBJ)/air.o $(GPU_OBJ) $(OBJ)/pngw.o

$(OBJ)/live_sampler.o: live/sampler.c live/sampler.h src/audioio.h | $(OBJ)
	$(CC) $(CFLAGS) -c -o $@ live/sampler.c

$(OBJ)/live_audio.o: live/audio.c live/audio.h live/sampler.h src/piano.h | $(OBJ)
	$(CC) $(CFLAGS) -c -o $@ live/audio.c

LIVE_OBJ = $(OBJ)/live_audio.o $(OBJ)/live_sampler.o $(OBJ)/audioio.o
$(BIN)/piano_live: live/piano_live.c $(LIVE_OBJ) $(ENGINE_OBJ) src/piano.h | $(BIN)
	$(CC) $(CFLAGS) -o $@ live/piano_live.c $(LIVE_OBJ) $(ENGINE_OBJ) $(LDLIBS) -pthread $(GPU_LINK) $(AUDIOFW)

# windowed keyboard (needs wgpu-native: ./fetch_wgpu.sh, and GLFW: brew install glfw)
$(OBJ)/kbd_wgsl.h: live/kbd.wgsl | $(OBJ)
	cd live && xxd -i kbd.wgsl > ../$(OBJ)/kbd_wgsl.h

$(BIN)/piano_kbd: live/piano_kbd.c $(OBJ)/kbd_wgsl.h $(LIVE_OBJ) $(ENGINE_OBJ) src/piano.h live/audio.h live/sampler.h | $(BIN)
	$(CC) $(CFLAGS) $(GPUFLAGS) $(GLFWF) -o $@ live/piano_kbd.c $(LIVE_OBJ) $(ENGINE_OBJ) $(LDLIBS) -pthread $(GPULIBS) $(GLFWL) $(AUDIOFW)

test: all
	python3 -I tests/test_piano.py -v

clean:
	rm -rf $(BIN) $(OBJ)
.PHONY: all clean test

# ---- GPU backend (WebGPU via wgpu-native; run ./fetch_wgpu.sh once to download it) ----
$(OBJ)/airgpu_wgsl.h: src/airgpu.wgsl | $(OBJ)
	cd src && xxd -i airgpu.wgsl > ../$(OBJ)/airgpu_wgsl.h.tmp && sed 's/airgpu_wgsl/airgpu_wgsl/g' ../$(OBJ)/airgpu_wgsl.h.tmp > ../$(OBJ)/airgpu_wgsl.h && rm ../$(OBJ)/airgpu_wgsl.h.tmp

$(OBJ)/airgpu.o: src/airgpu.c src/airgpu.h src/air_internal.h $(OBJ)/airgpu_wgsl.h | $(OBJ)
	$(CC) $(CFLAGS) $(GPUFLAGS) -c -o $@ src/airgpu.c

$(BIN)/airgpu_test: tools/airgpu_test.c $(OBJ)/airgpu.o $(OBJ)/air.o $(OBJ)/pngw.o | $(BIN)
	$(CC) $(CFLAGS) $(GPUFLAGS) -o $@ tools/airgpu_test.c $(OBJ)/airgpu.o $(OBJ)/air.o $(OBJ)/pngw.o $(LDLIBS) -pthread $(GPULIBS)

$(BIN)/airviz: tools/airviz.c $(OBJ)/airgpu.o $(OBJ)/air.o $(OBJ)/piano.o $(OBJ)/pngw.o $(OBJ)/audioio.o | $(BIN)
	$(CC) $(CFLAGS) $(GPUFLAGS) $(GLFWF) -o $@ tools/airviz.c $(OBJ)/airgpu.o $(OBJ)/air.o $(OBJ)/piano.o $(OBJ)/pngw.o $(OBJ)/audioio.o $(LDLIBS) -pthread $(GPULIBS) $(GLFWL)
