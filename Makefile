# make                -> OpenMP/CPU  : bin/mainDiff_cpu
# make BACKEND=cuda   -> CPU + CUDA  : bin/mainDiff_cuda   (rigid-network solver runs on the GPU)
# Run the executable from the project root so the relative Data/ paths in main.cpp resolve.
BACKEND ?= cpu
ARCH    ?= sm_61
CUDA_HOME ?= /usr/local/cuda

CC   = g++
NVCC = nvcc
INC  = -Isrc/common -Isrc/cpu -Isrc/cuda
CFLAGS = -O3 -ffast-math -mavx -march=skylake -Wall -std=c++11 -fopenmp -pthread -Wno-unused-variable $(INC) -MMD -MP

LDLIBS = -lrt
BUILD  = build/$(BACKEND)
TARGET = bin/mainDiff_$(BACKEND)
OBJS   = $(BUILD)/main.o $(BUILD)/moduleSupportFuncts.o $(BUILD)/moduleParticleDiffusion.o $(BUILD)/moduleForce.o $(BUILD)/moduleODEsolver.o

ifeq ($(BACKEND),cuda)
CFLAGS += -DUSE_CUDA
OBJS   += $(BUILD)/moduleParticleDiffusionCUDA.o $(BUILD)/moduleForceCUDA.o
LDLIBS += -L$(CUDA_HOME)/lib64 -lcudart
else ifneq ($(BACKEND),cpu)
$(error BACKEND must be cpu or cuda)
endif

all: $(TARGET)

$(TARGET): $(OBJS)
	@mkdir -p bin
	$(CC) $(OBJS) -o $@ $(CFLAGS) $(LDLIBS)

$(BUILD)/%.o: src/%.cpp
	@mkdir -p $(BUILD)
	$(CC) -c $< -o $@ $(CFLAGS)

$(BUILD)/%.o: src/common/%.cpp
	@mkdir -p $(BUILD)
	$(CC) -c $< -o $@ $(CFLAGS)

$(BUILD)/%.o: src/cpu/%.cpp
	@mkdir -p $(BUILD)
	$(CC) -c $< -o $@ $(CFLAGS)

# no -MMD/-MP here: older nvcc rejects them, so depend on every header instead
$(BUILD)/%.o: src/cuda/%.cu $(wildcard src/*/*.h)
	@mkdir -p $(BUILD)
	$(NVCC) -c $< -o $@ -arch=$(ARCH) $(INC)

-include $(OBJS:.o=.d)

clean:
	rm -rf build bin

.PHONY: all clean

