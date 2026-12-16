ARCH ?= sm_120

all: build/libdrakeyr_sm120.so build/libdrakeyr_sm120_v2.so

build/libdrakeyr_sm120.so: cuda/drakeyr_sm120.cu
	mkdir -p build
	nvcc -O3 -arch=$(ARCH) -Xcompiler -fPIC -shared $< -o $@

build/libdrakeyr_sm120_v2.so: cuda/drakeyr_sm120_v2.cu
	mkdir -p build
	nvcc -O3 -arch=$(ARCH) -Xcompiler -fPIC -shared $< -o $@

clean:
	rm -rf build
