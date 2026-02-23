# Compiler
CC = gcc
# Compilation flags to enforce strict ANSI C compliance and error reporting
CFLAGS = -ansi -Wall -Wextra -Werror -pedantic-errors
# Target executable name
TARGET = symnmf
# Object files needed for the target
OBJECTS = symnmf.o

# Default rule to build the executable
$(TARGET): $(OBJECTS)
	$(CC) $(CFLAGS) -o $(TARGET) $(OBJECTS) -lm

# Rule to compile symnmf.o from symnmf.c with symnmf.h as a dependency
symnmf.o: symnmf.c symnmf.h
	$(CC) $(CFLAGS) -c symnmf.c

# Rule to clean up generated files
clean:
	rm -f $(TARGET) $(OBJECTS)
