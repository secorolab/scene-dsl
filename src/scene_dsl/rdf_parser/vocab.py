# SPDX-License-Identifier: MPL-2.0
from rdf_utils.models.vocab import (
    URI_QUDT_QK_ANG_VEL,
    URI_QUDT_QK_FORCE,
    URI_QUDT_QK_LIN_ACCEL,
    URI_QUDT_QK_TORQUE,
)
from rdf_utils.namespace import URL_SECORO_MM
from rdflib import Namespace

NS_XML = Namespace("https://www.w3.org/TR/2006/REC-xml11-20060816#")
NS_URDF = Namespace("https://wiki.ros.org/urdf/XML/")
NS_MJCF = Namespace("https://mujoco.readthedocs.io/en/stable/XMLreference.html#")
NS_USD = Namespace("https://openusd.org/release/spec.html#")
NS_MM_ROS = Namespace("https://index.ros.org/p/")
NS_MM_BDD = Namespace(f"{URL_SECORO_MM}/acceptance-criteria/bdd#")
NS_MM_SENS = Namespace(f"{URL_SECORO_MM}/robot/sensors#")

URI_SENS_PRED_UPDATE_RATE = NS_MM_SENS["update-rate"]
URI_SENS_PRED_CAMERA_KIND = NS_MM_SENS["camera-kind"]
URI_SENS_PRED_FIELD_OF_VIEW = NS_MM_SENS["field-of-view"]
URI_SENS_PRED_FRAME = NS_MM_SENS["frame"]
URI_SENS_PRED_RESOLUTION_HEIGHT = NS_MM_SENS["resolution-height"]
URI_SENS_PRED_RESOLUTION_WIDTH = NS_MM_SENS["resolution-width"]
URI_SENS_TYPE_CAMERA = NS_MM_SENS["Camera"]
URI_SENS_TYPE_FORCE_TORQUE_SENSOR = NS_MM_SENS["ForceTorqueSensor"]
URI_SENS_TYPE_IMU = NS_MM_SENS["IMU"]

CAMERA_OBSERVES = {
    "rgb": ["image"],
    "depth": ["depth-image"],
    "rgbd": ["image", "depth-image"],
}
OBSERVED_QUANTITIES = {
    "force": URI_QUDT_QK_FORCE,
    "torque": URI_QUDT_QK_TORQUE,
    "angular-velocity": URI_QUDT_QK_ANG_VEL,
    "linear-acceleration": URI_QUDT_QK_LIN_ACCEL,
    "orientation": NS_MM_SENS["orientation"],
    "image": NS_MM_SENS["image"],
    "depth-image": NS_MM_SENS["depth-image"],
}

URI_XML_DOCUMENT = NS_XML["document"]
URI_URDF_ROBOT = NS_URDF["robot"]
URI_MJCF_MUJOCO = NS_MJCF["mujoco"]
URI_USD_STAGE = NS_USD["stage"]

# Scene DSL historically uses these stable BDD vocabulary IRIs. They live here so
# scene-dsl owns its RDF representation without depending on bdd-dsl.
URI_BDD_TYPE_SCENE = NS_MM_BDD["Scene"]
URI_BDD_TYPE_SCENE_OBJ = NS_MM_BDD["SceneHasObjects"]
URI_BDD_TYPE_SCENE_WS = NS_MM_BDD["SceneHasWorkspaces"]
URI_BDD_TYPE_SCENE_AGN = NS_MM_BDD["SceneHasAgents"]
URI_BDD_TYPE_SET = NS_MM_BDD["Set"]
URI_BDD_TYPE_CONST_SET = NS_MM_BDD["ConstantSet"]
URI_BDD_PRED_ELEMS = NS_MM_BDD["elements"]
URI_BDD_PRED_OF_SCENE = NS_MM_BDD["of-scene"]
