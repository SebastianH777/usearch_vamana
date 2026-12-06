if (USEARCH_BUILD_TEST_CPP)
    add_executable(test_cpp test.cpp)
    setup_target(test_cpp)
    include(CTest)
    enable_testing()
    add_test(NAME test_cpp COMMAND test_cpp)

    target_include_directories(test_cpp PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/../stringzilla/include)

    # Export the dynamic symbol table so `backtrace_symbols` / `std::stacktrace`
    # can resolve function names when the in-test crash handler fires.
    set_target_properties(test_cpp PROPERTIES ENABLE_EXPORTS ON)

    if (CMAKE_CXX_COMPILER_ID STREQUAL "GNU" OR CMAKE_CXX_COMPILER_ID MATCHES "Clang")
        target_compile_options(test_cpp PRIVATE -Wno-vla -Wno-unused-function -Wno-cast-function-type)
    endif ()
endif ()

if (USEARCH_BUILD_BENCH_CPP)
    include(clipp)
    add_executable(bench_cpp bench.cpp)
    setup_target(bench_cpp)
    target_include_directories(bench_cpp PRIVATE ${clipp_SOURCE_DIR}/include)
endif ()

foreach(target IN ITEMS probar_indices comparar_recall50 comparar_hnsw_default50)
    add_executable(${target} ${target}.cpp)
    setup_target(${target})
    target_compile_features(${target} PRIVATE cxx_std_17)
    target_compile_definitions(${target} PRIVATE NOMINMAX)
endforeach()

if (MSVC)
    target_compile_options(comparar_recall50 PRIVATE /arch:AVX2)
    target_compile_options(comparar_hnsw_default50 PRIVATE /arch:AVX2)
endif()
