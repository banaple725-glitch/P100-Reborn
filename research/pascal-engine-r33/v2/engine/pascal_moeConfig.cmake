include(CMakeFindDependencyMacro)
find_dependency(CUDAToolkit 12.6)
include("${CMAKE_CURRENT_LIST_DIR}/pascal_moe_targets.cmake")
