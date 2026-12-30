cmake_minimum_required(VERSION 3.8)
project(people_recognition_2d)

find_package(ament_cmake REQUIRED)
find_package(ament_cmake_python REQUIRED)

ament_python_install_package(${PROJECT_NAME} PACKAGE_DIR src/${PROJECT_NAME})

install(PROGRAMS
  scripts/get_people_recognition_2d
  scripts/people_recognition_2d_node
  scripts/people_recognition_2d_srv_test
  DESTINATION lib/${PROJECT_NAME}
)

if(BUILD_TESTING)
  find_package(ament_lint_auto REQUIRED)
  ament_lint_auto_find_test_dependencies()

  find_package(ament_cmake_pytest REQUIRED)
  ament_add_pytest_test(people_recognizer_2d test/test_people_recognizer_2d.py)
endif()

ament_package()
