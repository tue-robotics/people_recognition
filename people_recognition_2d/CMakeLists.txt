cmake_minimum_required(VERSION 3.5)
project(people_recognition_2d)

find_package(catkin REQUIRED)

catkin_python_setup()

catkin_package()



if(CATKIN_ENABLE_TESTING)
  catkin_add_nosetests(test)
endif()
