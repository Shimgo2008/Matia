from __future__ import annotations

import os
import sys

if __package__ in (None, ""):
    repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    if repo_root not in sys.path:
        sys.path.insert(0, repo_root)

from body.arm.elbow.muscle import MyoElbowController, snn_control_interface
from body.arm.elbow.spike import MyoSpikeLearner

lerner = MyoSpikeLearner(num_muscles=6)
controller = MyoElbowController()
lerner.load_brain("final_brain_model.json")
lerner.reset_dynamics()
snn_control_interface(controller, lerner, target_angle=0.0)
