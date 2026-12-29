cmake_minimum_required(VERSION 3.8)
project(iiwa_platform_description)

find_package(ament_cmake REQUIRED)
find_package(rosidl_default_generators REQUIRED)

rosidl_generate_interfaces(${PROJECT_NAME}
  "action/TransferLevel.action"
)

install(DIRECTORY launch urdf worlds materials config DESTINATION share/${PROJECT_NAME})
install(DIRECTORY maps DESTINATION share/${PROJECT_NAME} OPTIONAL)

install(PROGRAMS
  scripts/aux_agv_patrol.py
  scripts/fra2mo_boarding.py
  scripts/fra2mo_inspection.py
  scripts/fra2mo_p1_bridge.py
  scripts/gate_stripe_vision.py
  scripts/gdino_worker.py
  scripts/iiwa_transfer_server.py
  scripts/generate_iiwa_transfer.py
  scripts/mission_coordinator.py
  DESTINATION lib/${PROJECT_NAME}
)

ament_package()
