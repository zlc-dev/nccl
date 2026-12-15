NVCC ?= nvcc
CUDA_ARCH ?= sm_86
NCCL_HOME ?= $(abspath ../build)
TARGET := build/zipccl_reduce_scatter_perf
MPI_TARGET := build/zipccl_reduce_scatter_perf_mpi
MPICXX ?= mpicxx
MPI_CPPFLAGS ?= $(shell $(MPICXX) --showme:compile)
MPI_LDFLAGS ?= $(shell $(MPICXX) --showme:link)

.PHONY: all zipccl_reduce_scatter_perf zipccl_reduce_scatter_perf_mpi
.PHONY: check-zipccl-frames
check-zipccl-frames:
	mkdir -p build
	$(NVCC) -O3 -std=c++17 -arch=$(CUDA_ARCH) -I../src/device -I../src -I../src/include -I../src/include/plugin -I$(NCCL_HOME)/include \
	  -DNCCL_OS_LINUX --extended-lambda -maxrregcount=96 -rdc=true \
	  zipccl_frame_formats.cu -o build/zipccl_frame_formats
	./build/zipccl_frame_formats

.DEFAULT_GOAL := all
all: $(TARGET)
zipccl_reduce_scatter_perf: $(TARGET)
zipccl_reduce_scatter_perf_mpi: $(MPI_TARGET)

$(TARGET): zipccl_reduce_scatter_perf.cu $(NCCL_HOME)/include/nccl.h $(NCCL_HOME)/lib/libnccl.so
	mkdir -p $(@D)
	$(NVCC) -O3 -std=c++17 -arch=$(CUDA_ARCH) -I$(NCCL_HOME)/include $< \
	  -L$(NCCL_HOME)/lib -Xcompiler -pthread -Xlinker -rpath=$(NCCL_HOME)/lib -lnccl -o $@

$(MPI_TARGET): zipccl_reduce_scatter_perf.cu $(NCCL_HOME)/include/nccl.h $(NCCL_HOME)/lib/libnccl.so
	mkdir -p $(@D)
	$(NVCC) -O3 -std=c++17 -arch=$(CUDA_ARCH) -DZIPCCL_BENCH_MPI -DOMPI_SKIP_MPICXX \
	  -I$(NCCL_HOME)/include $(MPI_CPPFLAGS) $< -L$(NCCL_HOME)/lib \
	  -Xcompiler -pthread -Xlinker -rpath=$(NCCL_HOME)/lib -lnccl $(MPI_LDFLAGS) -o $@
