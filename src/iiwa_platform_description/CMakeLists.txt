cmake_minimum_required(VERSION 3.8)
project(iiwa_platform_description)

find_package(ament_cmake REQUIRED)

install(DIRECTORY launch urdf worlds materials config DESTINATION share/${PROJECT_NAME})

install(PROGRAMS scripts/fra2mo_boarding.py DESTINATION lib/${PROJECT_NAME})

ament_package()
