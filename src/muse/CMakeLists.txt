# Strata-V100 Muse-Glimmer 1.5 engine, built against the vendored llama.cpp targets.
# Included from third_party/llama.cpp/tools/CMakeLists.txt.

add_executable(strata-muse strata_muse.cpp)
target_include_directories(strata-muse PRIVATE
    ${CMAKE_SOURCE_DIR}/include
    ${CMAKE_SOURCE_DIR}/common
    ${CMAKE_SOURCE_DIR}/tools/server)
find_package(CUDAToolkit QUIET)
target_link_libraries(strata-muse PRIVATE
    llama-server-impl
    server-context
    llama
    CUDA::cudart)
