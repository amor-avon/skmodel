ARCH      ?= sm_60
HOST_COMP ?= mpicc
NVCC      ?= nvcc
CXXFLAGS  ?= -O1 -std=c++98 -Wall -Wextra -Wno-unknown-pragmas
NVCCFLAGS ?= -O1 -std=c++11 --fmad=false
BUILD_DIR ?= bin

.PHONY: all cuda cpu
all: cuda cpu
cuda: $(BUILD_DIR)/poisson_cuda

$(BUILD_DIR)/poisson_cuda: poisson_cuda.cu cuda_kernels.cuh ../v8/poisson.h
	mkdir -p "$(BUILD_DIR)"
	$(NVCC) -arch=$(ARCH) -ccbin=$(HOST_COMP) $(NVCCFLAGS) \
		-DOMPI_SKIP_MPICXX -DMPICH_SKIP_MPICXX -I../v8 -o "$@" poisson_cuda.cu -lstdc++ -lm

cpu:
	$(MAKE) -C ../stage2_mpi all hybrid BUILD_DIR="$(abspath $(BUILD_DIR))" \
		CXXFLAGS="$(CXXFLAGS)" CPPFLAGS="-DCOURSE_FAST_GEOMETRY $(CPPFLAGS)"
