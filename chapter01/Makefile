CC = nvcc

all: vecAdd

vecAdd:
	$(CC) --compiler-options "-Wall -Wextra" vecAdd.cu -o vecAdd

memory: vecAdd
	compute-sanitizer ./vecAdd

clean:
	rm -f ./vecAdd

.PHONY: all memory clean
