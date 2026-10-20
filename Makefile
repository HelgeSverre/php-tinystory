PHP ?= php85
CC ?= clang
UNAME := $(shell uname -s)
ifeq ($(UNAME),Darwin)
LIB := native/build/libtinystory.dylib
LINK := -dynamiclib -framework Accelerate
else
LIB := native/build/libtinystory.so
LINK := -shared -lopenblas -lm
endif

.PHONY: native test format lint
native: $(LIB)

$(LIB): native/tensor.c native/tensor.h
	mkdir -p native/build
	$(CC) -O3 -std=c11 -fPIC -Wall -Wextra -Werror native/tensor.c $(LINK) -o $(LIB).tmp
	mv $(LIB).tmp $(LIB)

test: native
	$(PHP) -d ffi.enable=1 vendor/bin/pest

format:
	$(PHP) vendor/bin/pint

lint:
	$(PHP) vendor/bin/pint --test
