# ifeq ($(parallel),false)
### run this
# else
### or this
# endif

CC = g++
# CFLAGS = -O3 -ffast-math -mavx -march=skylake -Wall -std=c++11 -static -lrt -pthread -Wno-unused-variable
CFLAGS = -O3 -ffast-math -mavx -march=skylake -Wall -std=c++11 -lrt -fopenmp -pthread -Wno-unused-variable

TARGET = mainDiff

all: $(TARGET)

$(TARGET): load.o simsolve.o force.o ode.o suppfunc.o
	$(CC) load.o simsolve.o force.o ode.o  suppfunc.o -o $(TARGET) $(CFLAGS)

load.o: main.cpp
	$(CC) -c main.cpp -o load.o $(CFLAGS)

simsolve.o: moduleParticleDiffusion.cpp moduleParticleDiffusion.h
	$(CC) -c moduleParticleDiffusion.cpp -o simsolve.o $(CFLAGS)

force.o: moduleForce.cpp moduleForce.h
	$(CC) -c moduleForce.cpp -o force.o $(CFLAGS)

ode.o: moduleODEsolver.cpp moduleODEsolver.h
	$(CC) -c moduleODEsolver.cpp -o ode.o $(CFLAGS)

suppfunc.o: moduleSupportFuncts.cpp moduleSupportFuncts.h
	$(CC) -c moduleSupportFuncts.cpp -o suppfunc.o $(CFLAGS)

# cudaSUM.o: 
# 	nvcc -O3 -c cudaSUM.cu 

#run: all
#	./$(TARGET)

clean:
	rm *.o $(TARGET)


	
