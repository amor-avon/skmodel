# Сборка на Полюсе: make
# gcc 4.8.5 на Полюсе понимает OpenMP 3.1 — этого достаточно.
CXX      = g++
CXXFLAGS = -O3 -Wall -Wno-unknown-pragmas

all: poisson_seq poisson_omp

# Последовательная версия: тот же исходник без -fopenmp, прагмы игнорируются
poisson_seq: poisson.cpp
	$(CXX) $(CXXFLAGS) -o $@ $<

# OpenMP-версия
poisson_omp: poisson.cpp
	$(CXX) $(CXXFLAGS) -fopenmp -o $@ $<

clean:
	rm -f poisson_seq poisson_omp

.PHONY: all clean
