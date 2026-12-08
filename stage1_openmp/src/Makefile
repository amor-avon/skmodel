# Сборка:      make           (последовательная и OpenMP-версии)
# Тесты:       make test
# Компилятор:  g++ 4.8.5 на Polus (OpenMP 3.1), оптимизация -O1 (требование к замерам);
#              можно CXX=xlC CXXFLAGS="-O1 -qarch=pwr8"
CXX      ?= g++
CXXFLAGS ?= -O1 -Wall -Wno-unknown-pragmas
OMPFLAG  ?= -fopenmp

SRC = poisson.cpp
HDR = poisson.h

all: poisson_seq poisson_omp

# Последовательная версия: тот же исходник без OpenMP, прагмы игнорируются
poisson_seq: main.cpp $(SRC) $(HDR)
	$(CXX) $(CXXFLAGS) -o $@ main.cpp $(SRC) -lm

poisson_omp: main.cpp $(SRC) $(HDR)
	$(CXX) $(CXXFLAGS) $(OMPFLAG) -o $@ main.cpp $(SRC) -lm

tests_seq: tests.cpp $(SRC) $(HDR)
	$(CXX) $(CXXFLAGS) -o $@ tests.cpp $(SRC) -lm

tests_omp: tests.cpp $(SRC) $(HDR)
	$(CXX) $(CXXFLAGS) $(OMPFLAG) -o $@ tests.cpp $(SRC) -lm

# Тесты гоняем и в последовательной, и в OpenMP-сборке (на 4 нитях)
test: tests_seq tests_omp
	./tests_seq
	OMP_NUM_THREADS=4 ./tests_omp

clean:
	rm -f poisson_seq poisson_omp tests_seq tests_omp

.PHONY: all test clean
