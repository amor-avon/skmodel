CXXFLAGS ?= -O1 -std=c++98 -Wall -Wextra -Wno-unknown-pragmas
MPICXX ?= mpicxx
BUILD_DIR ?= .
STAGE1 = ../v8

.PHONY: all hybrid clean
all: $(BUILD_DIR)/poisson_mpi $(BUILD_DIR)/poisson_seq
hybrid: $(BUILD_DIR)/poisson_hybrid $(BUILD_DIR)/poisson_seq

$(BUILD_DIR)/poisson_mpi: poisson_mpi.cpp $(STAGE1)/poisson.cpp $(STAGE1)/poisson.h | $(BUILD_DIR)
	$(MPICXX) $(CPPFLAGS) -DOMPI_SKIP_MPICXX -DMPICH_SKIP_MPICXX -I$(STAGE1) $(CXXFLAGS) \
		-o $@ poisson_mpi.cpp $(STAGE1)/poisson.cpp -lm

$(BUILD_DIR)/poisson_hybrid: poisson_mpi.cpp $(STAGE1)/poisson.cpp $(STAGE1)/poisson.h | $(BUILD_DIR)
	$(MPICXX) $(CPPFLAGS) -DOMPI_SKIP_MPICXX -DMPICH_SKIP_MPICXX -I$(STAGE1) $(CXXFLAGS) -fopenmp \
		-o $@ poisson_mpi.cpp $(STAGE1)/poisson.cpp -lm

$(BUILD_DIR)/poisson_seq: $(STAGE1)/main.cpp $(STAGE1)/poisson.cpp $(STAGE1)/poisson.h | $(BUILD_DIR)
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) -o $@ $(STAGE1)/main.cpp $(STAGE1)/poisson.cpp -lm

$(BUILD_DIR):
	mkdir -p "$@"

clean:
	rm -f "$(BUILD_DIR)/poisson_mpi" "$(BUILD_DIR)/poisson_hybrid" "$(BUILD_DIR)/poisson_seq"
