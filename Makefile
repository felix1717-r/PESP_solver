CXX := g++
CXXFLAGS := -O3 -std=c++20 -Wall -Wextra -Wshadow -Wconversion

SRC := $(wildcard src/*.cpp)
OBJ := $(SRC:.cpp=.o)

solver: $(OBJ)
	$(CXX) $(CXXFLAGS) -o $@ $(OBJ)

%.o: %.cpp
	$(CXX) $(CXXFLAGS) -c $< -o $@

clean:
	rm -f $(OBJ) solver
