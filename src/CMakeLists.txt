
add_library(matrix_lib INTERFACE)

target_include_directories(matrix_lib INTERFACE ${CMAKE_CURRENT_SOURCE_DIR})

add_executable(matrix_out MatrixTest.cpp)

target_link_libraries(matrix_out PRIVATE matrix_lib)