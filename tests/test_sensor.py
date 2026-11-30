import math

import numpy as np
import pytest
from rdf_utils.models.common import ModelBase
from rdf_utils.models.vocab import (
    URI_EXEC_PRED_HAS_KINEMATICS,
    URI_EXEC_PRED_HAS_MAPPING,
    URI_EXEC_PRED_MAPS,
    URI_EXEC_PRED_MODEL_ENTITY,
    URI_GEOM_TYPE_KTREE,
    URI_KC_PRED_JOINTS,
    URI_KC_TYPE_REVOLUTE_JOINT,
    URI_QUDT_TYPE_QUANTITY,
)
from rdflib import RDF, XSD, Graph, Literal, URIRef
from rdflib.namespace import SOSA
from textx import TextXSemanticError

from scene_dsl.langs import scenex_metamodel
from scene_dsl.rdf.scenex import create_scenex_model_graph
from scene_dsl.rdf.sensors import CAMERA_TYPES, OBSERVED_QUANTITIES, URI_QUDT_PRED_VALUE
from scene_dsl.rdf_parser.kinematics import get_kinematic_mappings
from scene_dsl.rdf_parser.scenex import SceneInstanceModel
from scene_dsl.rdf_parser.sensors import CameraModel, SensorModel, get_update_rate
from scene_dsl.rdf_parser.vocab import (
    URI_SENS_PRED_CAMERA_KIND,
    URI_SENS_PRED_FIELD_OF_VIEW,
    URI_SENS_PRED_FRAME,
    URI_SENS_PRED_UPDATE_RATE,
    URI_SENS_TYPE_CAMERA,
    URI_SENS_TYPE_FORCE_TORQUE_SENSOR,
    URI_SENS_TYPE_IMU,
)

from .test_common import MODELS_DIR

TWO_AGENTS = """ns n = "https://example.test/"
obj set (ns=n) objs { object cup }
ws set (ns=n) wss { workspace table }
agn set (ns=n) agns { agent robot, agent helper }
scene (ns=n) s { obj set <objs> ws set <wss> agn set <agns> }
"""


def test_lab_scenex_agent_tree_link_and_sensors_emit_rdf():
    model = scenex_metamodel().model_from_file(MODELS_DIR / "lab.scenex")
    scene_inst = model.scene_insts[0]
    panda = next(agent for agent in scene_inst.modelled_agns if agent.agn.name == "panda")
    tree = panda.models[0].mappings[0].tree
    joint = next(joint for joint in tree.joints_spec.joints if joint.name == "panda_joint1")
    sensor = next(sensor for sensor in panda.sensors if sensor.name == "wrist_cam")
    ft_sensor = next(sensor for sensor in panda.sensors if sensor.name == "wrist_ft")
    imu_sensor = next(sensor for sensor in panda.sensors if sensor.name == "wrist_imu")

    assert tree in scene_inst.kgraph.trees[0].trees
    orientation = tree.bodies[0].frames[0].poses[0].orientation
    assert np.allclose(orientation.spec.rotation_matrix, np.eye(3))

    graph = create_scenex_model_graph(model)

    assert (scene_inst.kgraph.trees[0].uri, RDF.type, URI_GEOM_TYPE_KTREE) in graph
    assert (tree.uri, RDF.type, URI_GEOM_TYPE_KTREE) in graph
    assert (joint.uri, RDF.type, URI_KC_TYPE_REVOLUTE_JOINT) in graph
    assert (tree.uri, URI_KC_PRED_JOINTS, joint.uri) in graph
    assert (panda.modelled_uri, RDF.type, SOSA.Platform) in graph
    for platform_sensor in (sensor, ft_sensor, imu_sensor):
        assert (platform_sensor.uri, RDF.type, SOSA.Sensor) in graph
        assert (panda.modelled_uri, SOSA.hosts, platform_sensor.uri) in graph
        assert (
            platform_sensor.uri,
            URI_EXEC_PRED_HAS_KINEMATICS,
            platform_sensor.frame.uri,
        ) in graph
        assert (platform_sensor.uri, URI_SENS_PRED_FRAME, platform_sensor.frame.uri) in graph

        update_rate = graph.value(platform_sensor.uri, URI_SENS_PRED_UPDATE_RATE)
        assert (update_rate, RDF.type, URI_QUDT_TYPE_QUANTITY) in graph
        assert (
            update_rate,
            URI_QUDT_PRED_VALUE,
            Literal(platform_sensor.update_rate, datatype=XSD.double),
        ) in graph
        assert get_update_rate(graph, ModelBase(platform_sensor.uri, graph=graph)) == (
            platform_sensor.update_rate
        )

    assert (sensor.uri, RDF.type, URI_SENS_TYPE_CAMERA) in graph
    assert (sensor.uri, URI_SENS_PRED_CAMERA_KIND, CAMERA_TYPES[sensor.cam_type]) in graph
    assert (
        graph.value(sensor.uri, URI_SENS_PRED_FIELD_OF_VIEW),
        RDF.type,
        URI_QUDT_TYPE_QUANTITY,
    ) in graph

    assert (ft_sensor.uri, RDF.type, URI_SENS_TYPE_FORCE_TORQUE_SENSOR) in graph
    assert (imu_sensor.uri, RDF.type, URI_SENS_TYPE_IMU) in graph
    for platform_sensor in (ft_sensor, imu_sensor):
        for observed in platform_sensor.observes:
            assert (
                platform_sensor.uri,
                SOSA.observes,
                OBSERVED_QUANTITIES[observed],
            ) in graph


def test_get_update_rate_accepts_direct_literal_without_model_type():
    graph = Graph()
    model = ModelBase(URIRef("urn:test:provider"), types={URIRef("urn:test:unrelated-type")})
    graph.add((model.id, URI_SENS_PRED_UPDATE_RATE, Literal(5.0)))

    assert get_update_rate(graph, model) == 5.0


def test_two_agents_may_each_carry_a_wrist_camera(tmp_path):
    """A sensor is scoped by its agent, so one name serves every robot that has one."""
    (tmp_path / "two.scene").write_text(TWO_AGENTS)
    path = tmp_path / "two.scenex"
    path.write_text(
        """import "two.scene"
ns n = "https://example.test/"
ktree (ns=n) r_tree { root: <r_body.r_wrist> body r_body { frame r_wrist { } } joints { } }
ktree (ns=n) h_tree { root: <h_body.h_wrist> body h_body { frame h_wrist { } } joints { } }
scene inst (ns=n) sx {
    scene: <s>
    agn <agns.robot> {
        model r-mjc as mjcf {sys path = "r.xml" map tree <r_tree> }
        camera wrist { frame: <r_tree.r_body.r_wrist> type: rgb resolution: (640, 480)
            fov: 1.2 rad update-rate: 30.0 Hz }
    }
    agn <agns.helper> {
        model h-mjc as mjcf {sys path = "h.xml" map tree <h_tree> }
        camera wrist { frame: <h_tree.h_body.h_wrist> type: rgb resolution: (640, 480)
            fov: 1.2 rad update-rate: 30.0 Hz }
    }
}
"""
    )
    model = scenex_metamodel().model_from_file(path)
    graph = create_scenex_model_graph(model)
    cams = {a.agn.name: a.sensors[0].uri for a in model.scene_insts[0].modelled_agns}
    assert cams["robot"] == URIRef("https://example.test/sx/robot/wrist")
    assert cams["helper"] == URIRef("https://example.test/sx/helper/wrist")
    for uri in cams.values():
        assert (uri, URI_SENS_PRED_FRAME, None) in graph


def test_an_agents_sensors_are_read_with_the_entities_its_own_models_map(tmp_path):
    """The helper's model maps the robot's sensor too, but only the hosting agent's count."""
    (tmp_path / "two.scene").write_text(TWO_AGENTS)
    path = tmp_path / "two.scenex"
    path.write_text(
        """import "two.scene"
ns n = "https://example.test/"
ktree (ns=n) r_tree { root: <r_body.r_wrist> body r_body { frame r_wrist { } } joints { } }
ktree (ns=n) h_tree { root: <h_body.h_wrist> body h_body { frame h_wrist { } } joints { } }
scene inst (ns=n) sx {
    scene: <s>
    agn <agns.robot> {
        model r-mjc as mjcf { sys path = "r.xml" map tree <r_tree>
            map sensor <ft> force to "ft_force", torque to "ft_torque"
            map sensor <wrist> to "wrist_cam" }
        force-torque ft { frame: <r_tree.r_body.r_wrist> observes: force torque
            update-rate: 500.0 Hz }
        camera wrist { frame: <r_tree.r_body.r_wrist> type: rgb resolution: (640, 480)
            fov: 45 deg update-rate: 30.0 Hz }
    }
    agn <agns.helper> {
        model h-mjc as mjcf { sys path = "h.xml" map tree <h_tree> }
    }
}
"""
    )
    scenex = scenex_metamodel().model_from_file(path)
    graph = create_scenex_model_graph(scenex)
    [scene_inst] = scenex.scene_insts
    robot, helper = scene_inst.modelled_agns
    ft_uri, camera_uri = (sensor.uri for sensor in robot.sensors)
    foreign = URIRef(f"{helper.models[0].uri}/ft")
    graph.add((helper.models[0].uri, URI_EXEC_PRED_HAS_MAPPING, foreign))
    graph.add((foreign, URI_EXEC_PRED_MAPS, ft_uri))
    graph.add((foreign, SOSA.observes, OBSERVED_QUANTITIES["force"]))
    graph.add((foreign, URI_EXEC_PRED_MODEL_ENTITY, Literal("not_mine")))

    instance = SceneInstanceModel(scene_inst.uri, graph)
    ft = instance.agent_sensors[robot.agn.uri][ft_uri]
    camera = instance.agent_sensors[robot.agn.uri][camera_uri]

    assert instance.agent_sensors[helper.agn.uri] == {}
    assert type(ft) is SensorModel
    assert ft.frame == robot.sensors[0].frame.uri
    assert ft.update_rate == 500.0
    assert ft.observes == {OBSERVED_QUANTITIES["force"], OBSERVED_QUANTITIES["torque"]}
    assert ft.entity is None
    assert ft.entities == {
        OBSERVED_QUANTITIES["force"]: "ft_force",
        OBSERVED_QUANTITIES["torque"]: "ft_torque",
    }
    assert isinstance(camera, CameraModel)
    assert (camera.kind, camera.width, camera.height) == (CAMERA_TYPES["rgb"], 640, 480)
    assert camera.fov == pytest.approx(math.radians(45))
    assert camera.observes == set() and camera.entities == {}
    assert camera.entity == "wrist_cam"
    # a sensor's mapping names what measures it, not a body or tree the model moves
    [model] = instance.agent_models[robot.agn.uri].values()
    assert [mapping.target_id for mapping in get_kinematic_mappings(model)] == [
        robot.models[0].mappings[0].target.uri
    ]


@pytest.mark.parametrize(
    "mapping",
    [
        'map sensor <wrist> force to "f"',
        'map sensor <ft> orientation to "o"',
        'map sensor <ft> force to "a", force to "b"',
    ],
    ids=["camera-observes-nothing", "not-observed", "mapped-twice"],
)
def test_a_sensor_maps_only_quantities_it_observes_once_each(tmp_path, mapping):
    (tmp_path / "two.scene").write_text(TWO_AGENTS)
    path = tmp_path / "one.scenex"
    path.write_text(
        f"""import "two.scene"
ns n = "https://example.test/"
ktree (ns=n) r_tree {{ root: <r_body.r_wrist> body r_body {{ frame r_wrist {{ }} }} joints {{ }} }}
scene inst (ns=n) sx {{
    scene: <s>
    agn <agns.robot> {{
        model r-mjc as mjcf {{ sys path = "r.xml" map tree <r_tree> {mapping} }}
        force-torque ft {{ frame: <r_tree.r_body.r_wrist> observes: force torque
            update-rate: 500.0 Hz }}
        camera wrist {{ frame: <r_tree.r_body.r_wrist> type: rgb resolution: (640, 480)
            fov: 45 deg update-rate: 30.0 Hz }}
    }}
}}
"""
    )
    with pytest.raises(TextXSemanticError, match="each mapped quantity is one the sensor observes"):
        scenex_metamodel().model_from_file(path)
