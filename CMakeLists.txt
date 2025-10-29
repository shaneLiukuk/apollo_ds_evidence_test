cmake_minimum_required(VERSION 3.5)
project(ds_evidence_test)

if(NOT CMAKE_CXX_STANDARD)
  set(CMAKE_CXX_STANDARD 14)
endif()
add_compile_options(
  -O3
  -g
)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
set(CURRENT_INCLUDE_DIRS "${CMAKE_SOURCE_DIR}") 
message("CURRENT_INCLUDE_DIRS: << " ${CURRENT_INCLUDE_DIRS})

message("PROJECT_SOURCE_DIR: << " ${PROJECT_SOURCE_DIR})
include_directories(
	${CURRENT_INCLUDE_DIRS}
)

file(GLOB PROJECT_TEST
  "unit_test.cc"
  "dst_evidence_test.cc"
  "dst_evidence.cc"
)

add_executable(unit_test ${PROJECT_TEST})

target_link_libraries(unit_test   
  glog
  yaml-cpp
  gtest
  gtest_main
  pthread
  )
