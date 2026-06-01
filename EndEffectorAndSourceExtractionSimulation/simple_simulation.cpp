#include <mujoco/mujoco.h>
#include <iostream>

int main() {
    // Load model
    char error[1000] = "Could not load model";
    mjModel* m = mj_loadXML("/home/robotronics/Projects/cpproboticframework/modules/Actuators/Robot/config/CombinedRobot/TIMArm9DoF//home/robotronics/Projects/cpproboticframework/modules/Actuators/Robot/config/CombinedRobot/TIMArm9DoF/tim_mujoco_source_gripper.xml", nullptr, error, 1000);
    if (!m) {
        std::cout << error << std::endl;
        return 1;
    }

    // Create data
    mjData* d = mj_makeData(m);

    // Compute forward kinematics
    mj_forward(m, d);

    // Get body id
    int body_id = mj_name2id(m, mjOBJ_BODY, "CU_In");

    // Get global position
    const mjtNum* pos = d->xpos + 3 * body_id;

    std::cout << "CU_In global position: "
              << pos[0] << " "
              << pos[1] << " "
              << pos[2] << std::endl;

    // Clean up
    mj_deleteData(d);
    mj_deleteModel(m);

    return 0;
}