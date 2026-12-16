set(TARGET llama-moe-io-bench)
add_executable(${TARGET} moe-io-bench.cpp)
install(TARGETS ${TARGET} RUNTIME)
# standalone: standard library + platform APIs only, no llama / llama-common
target_link_libraries(${TARGET} PRIVATE ${CMAKE_THREAD_LIBS_INIT})
target_compile_features(${TARGET} PRIVATE cxx_std_17)
