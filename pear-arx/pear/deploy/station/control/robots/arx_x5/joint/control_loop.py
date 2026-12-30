from pear.deploy.station.control.joint.control_loop import Braking, JointControlLoop
from pear.deploy.station.control.joint.recovery import MeasuredHoldRecovery
from pear.deploy.station.control.robots.arx_x5.joint.grippers import ARXX5GripperOperation


class ARXX5ControlLoop(JointControlLoop):
    GRIPPER_OPERATION_CLASS = ARXX5GripperOperation
    RECOVERY_POLICY_CLASS = MeasuredHoldRecovery
    BRAKING = Braking.MOVE_CAPS
    CHECKS_VELOCITY_RMS = True
