CXX := clang++ -O3 -std=c++20 -arch arm64
INCLUDES := -I native -I src -I include
LDFLAGS := -lpthread -framework Metal -framework Foundation -framework Accelerate

all: build/qwen36-test build/libqwen36_metal.dylib build/qwen36-http

build:
	mkdir -p build

build/metal_bridge.o: native/metal_bridge.mm native/metal_bridge.h | build
	$(CXX) -fobjc-arc -fPIC -I native -c native/metal_bridge.mm -o $@

build/test_main.o: src/test_main.cpp src/engine.hpp src/weights.hpp src/arena.hpp src/safetensors.hpp native/metal_bridge.h | build
	$(CXX) $(INCLUDES) -c src/test_main.cpp -o $@

build/qwen36-test: build/test_main.o build/metal_bridge.o
	$(CXX) $^ $(LDFLAGS) -o $@

build/c_api.o: src/c_api.cpp src/engine.hpp src/weights.hpp src/arena.hpp src/safetensors.hpp native/metal_bridge.h | build
	$(CXX) -fPIC $(INCLUDES) -c src/c_api.cpp -o $@

build/libqwen36_metal.dylib: build/c_api.o build/metal_bridge.o
	$(CXX) -shared $^ $(LDFLAGS) -o $@

build/http_server.o: src/http_server.cpp src/engine.hpp src/bpe_detok.hpp src/weights.hpp src/arena.hpp src/safetensors.hpp native/metal_bridge.h include/mm_sidecar_client.hpp | build
	$(CXX) $(INCLUDES) -c src/http_server.cpp -o $@

build/qwen36-http: build/http_server.o build/metal_bridge.o
	$(CXX) $^ $(LDFLAGS) -o $@

clean:
	rm -rf build

.PHONY: all clean
