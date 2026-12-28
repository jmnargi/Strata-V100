# cmake/strata_muse_patch.cmake - idempotently apply the Muse-Glimmer V100
# patches to the vendored (gitignored) third_party/llama.cpp checkout.
#
# Variables: STRATA_MUSE_SRC (path to llama.cpp checkout), STRATA_MUSE_PATCH (patch file).

if (NOT EXISTS "${STRATA_MUSE_SRC}/CMakeLists.txt")
    message(FATAL_ERROR "strata-muse: llama.cpp source not found at ${STRATA_MUSE_SRC}")
endif()

file(RELATIVE_PATH _muse_rel "${CMAKE_SOURCE_DIR}" "${STRATA_MUSE_SRC}")
if (_muse_rel MATCHES "^\\.\\.")
    message(FATAL_ERROR "strata-muse: source dir must be inside the Strata source tree")
endif()
string(REPLACE "\\" "/" _muse_rel "${_muse_rel}")

# --reverse --check succeeds when the patch is already applied (idempotent).
execute_process(
    COMMAND git apply --reverse --check -p1 --directory=${_muse_rel} "${STRATA_MUSE_PATCH}"
    WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}"
    OUTPUT_QUIET ERROR_QUIET
    RESULT_VARIABLE _rev)
if (_rev EQUAL 0)
    message(STATUS "strata-muse: V100 Muse-Glimmer llama.cpp patch already applied")
    return()
endif()

execute_process(
    COMMAND git apply --check -p1 --directory=${_muse_rel} "${STRATA_MUSE_PATCH}"
    WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}"
    OUTPUT_VARIABLE _chk_out ERROR_VARIABLE _chk_err
    RESULT_VARIABLE _chk)
if (NOT _chk EQUAL 0)
    message(FATAL_ERROR "strata-muse: cannot apply ${STRATA_MUSE_PATCH} to ${STRATA_MUSE_SRC}:\n${_chk_err}")
endif()

execute_process(
    COMMAND git apply -p1 --directory=${_muse_rel} "${STRATA_MUSE_PATCH}"
    WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}"
    OUTPUT_VARIABLE _apply_out ERROR_VARIABLE _apply_err
    RESULT_VARIABLE _apply)
if (NOT _apply EQUAL 0)
    message(FATAL_ERROR "strata-muse: patch failed:\n${_apply_err}")
endif()
message(STATUS "strata-muse: applied V100 Muse-Glimmer llama.cpp patch")
