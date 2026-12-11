from pathlib import Path
from uuid import uuid4

import pytest
from rdf_utils import DatasetFormat
from rdf_utils.models.prov import get_file_path
from rdf_utils.models.vocab import (
    URI_ENV_TYPE_OBJ_MODEL,
    URI_EXEC_PRED_HAS_CONFIG,
    URI_EXEC_PRED_HAS_MAPPING,
    URI_EXEC_PRED_MAPS,
    URI_EXEC_PRED_MODEL_ENTITY,
    URI_GEOM_TYPE_RIGID_BODY,
    URI_PROV_EXT_PRED_REL_PATH,
    URI_ROS_TYPE_PACKAGE,
)
from rdflib import DCTERMS, PROV, RDF, SDO, Dataset, Literal, Namespace, URIRef
from textx.exceptions import TextXSemanticError

from scene_dsl.classes.common import IHasNamespace, PackagePath
from scene_dsl.langs import scene_metamodel, scenex_metamodel
from scene_dsl.rdf.scene import create_scene_model_graph
from scene_dsl.rdf.scenex import URI_MJCF_MUJOCO, create_scenex_model_graph
from scene_dsl.rdf_parser.scene import SceneModel
from scene_dsl.rdf_parser.scenex import SceneInstanceModel, get_kinematic_mappings
from scene_dsl.rdf_parser.vocab import URI_BDD_TYPE_SCENE, URI_USD_STAGE

from .test_common import MODELS_DIR


def test_namespace_must_be_declared_by_the_model_class():
    class MissingNamespace(IHasNamespace):
        pass

    with pytest.raises(NotImplementedError, match="MissingNamespace"):
        _ = MissingNamespace(parent=object()).namespace


def test_scene_parses_and_generates_rdf():
    model = scene_metamodel().model_from_file(MODELS_DIR / "lab.scene")

    assert len(model.scene_models) > 0
    graph = create_scene_model_graph(model)
    parsed = SceneModel(graph, model.scene_models[0].uri)

    assert parsed.objects
    assert parsed.workspaces


def test_scene_parser_collects_agent_uris():
    model = scene_metamodel().model_from_str(
        'ns n="https://example.test/" agn set (ns=n) agents { agent robot } '
        "obj set (ns=n) objects { object box } "
        "scene (ns=n) s { agn set <agents> obj set <objects> }"
    )
    scene = model.scene_models[0]
    graph = create_scene_model_graph(model)
    whole_scene = SceneModel(graph, scene.uri)
    assert whole_scene.agents == {scene.agn_sets[0].agents[0].uri}
    assert whole_scene.objects == {scene.obj_sets[0].objects[0].uri}
    assert SceneModel(graph, scene.uri, component_ids=set()).agents == set()
    selected = SceneModel(graph, scene.uri, component_ids={scene.scene_agn_uri})
    assert selected.agents == whole_scene.agents
    assert not selected.objects
    graph.add((URIRef("urn:other-scene"), RDF.type, URI_BDD_TYPE_SCENE))
    with pytest.raises(ValueError, match="does not belong"):
        SceneModel(graph, URIRef("urn:other-scene"), component_ids={scene.scene_agn_uri})
    with pytest.raises(ValueError, match="does not belong"):
        SceneModel(graph, scene.uri, component_ids={URIRef("urn:missing-component")})
    with pytest.raises(TypeError, match="non-URI component"):
        SceneModel(graph, scene.uri, component_ids={Literal("invalid")})
    graph.set((scene.scene_agn_uri, RDF.type, URI_BDD_TYPE_SCENE))
    with pytest.raises(ValueError, match="has no category"):
        SceneModel(graph, scene.uri, component_ids={scene.scene_agn_uri})


def test_scene_parser_resolves_nested_workspace_compositions():
    model = scene_metamodel().model_from_file(MODELS_DIR / "lab.scene")
    scene = next(scene for scene in model.scene_models if scene.name == "sorting_scene")
    root_comp = scene.ws_comps[0]
    parsed = SceneModel(create_scene_model_graph(model), scene.uri)

    root_ws = parsed.workspaces[root_comp.ws.uri]
    assert root_ws.ws_comps == {comp.uri for comp in root_comp.ws_comps}
    for child_comp in root_comp.ws_comps:
        assert parsed._ws_comps[child_comp.uri] == child_comp.ws.uri
        assert parsed.workspaces[child_comp.ws.uri].objects == {
            obj.uri for obj in child_comp.objects
        }
        assert set(parsed.iter_workspace_objects(child_comp.ws.uri)) == {
            obj.uri for obj in child_comp.objects
        }


def test_scenex_references_scene_and_generates_rdf():
    model = scenex_metamodel().model_from_file(MODELS_DIR / "lab.scenex")
    assert len(model.scene_insts) > 0
    graph = create_scenex_model_graph(model)
    assert len(graph) > 0


@pytest.mark.parametrize("dataset_format", ["json-ld", "nquads", "trig"])
def test_example_scenex_serializes(dataset_format):
    # orjson, which rdflib uses for JSON-LD when installed, refuses a numpy float64 left uncast.
    model = scenex_metamodel().model_from_file(MODELS_DIR / "lab.scenex")
    dataset = Dataset()
    create_scenex_model_graph(model, dataset.graph(URIRef(uuid4().urn)))

    assert dataset.serialize(format=DatasetFormat(dataset_format))


def test_scenex_accepts_scene_level_usd_model():
    model = scenex_metamodel().model_from_str(
        """import "lab.scene"
scene inst (ns=scene_lab_mjc) usd_scene {
    scene: <pickplace_scene>
    model usd_stage as usd { sys path = "/tmp/scene.usda" }
}
""",
        file_name=str(MODELS_DIR / "usd_scene.scenex"),
    )

    scene_instance = model.scene_insts[0]
    resource = scene_instance.models[0]
    assert resource.model_kind == "usd"
    assert resource.model_spec.path == "/tmp/scene.usda"

    graph = create_scenex_model_graph(model)
    parsed = SceneInstanceModel(scene_instance.uri, graph)
    [resource] = parsed.models.values()
    assert URI_USD_STAGE in resource.types
    file = graph.value(resource.id, DCTERMS.source)
    assert isinstance(file, URIRef)
    assert get_file_path(graph, file) == Path("/tmp/scene.usda")


@pytest.mark.parametrize("path", ["missing.usd", "/absent/missing.usd"])
def test_missing_model_file_still_generates_the_graph(tmp_path, path):
    (tmp_path / "shared.scene").write_text(
        'ns n="https://example.test/"\n'
        "obj set (ns=n) objects { object container }\n"
        "ws set (ns=n) workspaces { workspace container-ws }\n"
        "agn set (ns=n) agents { agent robot }\n"
        "comp (ns=n) container-comp of ws <workspaces.container-ws> { "
        "obj <objects.container> }\n"
        "scene (ns=n) shared-scene { ws comp <container-comp> agn set <agents> }\n"
    )
    model_path = tmp_path / "shared.scenex"
    model_path.write_text(
        'import "shared.scene"\n'
        'ns x="https://example.test/instance/"\n'
        "scene inst (ns=x) shared-instance {\n"
        "  scene: <shared-scene>\n"
        "  kgraph (ns=x) graph { anchor: <world.root> body world { frame root {} } }\n"
        f'  model stage as usd {{ sys path = "{path}" map body <graph.world> to "world" }}\n'
        "}\n"
    )

    model = scenex_metamodel().model_from_file(model_path)
    graph = create_scenex_model_graph(model)

    file = graph.value(model.scene_insts[0].models[0].uri, DCTERMS.source)
    assert isinstance(file, URIRef)
    file_path = get_file_path(graph, file)
    assert file_path == tmp_path.resolve() / path
    assert not file_path.exists()
    assert graph.value(file, DCTERMS.identifier) is None


def test_scene_parser_resolves_scene_entity_body_by_name():
    model = scenex_metamodel().model_from_str(
        """import "lab.scene"
scene inst (ns=scene_lab_mjc) usd_scene {
    scene: <pickplace_scene>
    kgraph (ns=scene_lab_mjc) g { anchor: <world.root> body world { frame root { } } }
    model usd_stage as usd { sys path = "/tmp/scene.usda"
        map body <g.world> to "sim-world"
    }
}
""",
        file_name=str(MODELS_DIR / "usd_scene.scenex"),
    )
    graph = create_scenex_model_graph(model)
    parsed = SceneInstanceModel(model.scene_insts[0].uri, graph)

    assert parsed.get_body_for_resource_entity("sim-world", graph).id == URIRef(
        f"{model.scene_insts[0].namespace}g/world"
    )
    assert parsed.get_body_for_resource_entity("missing", graph) is None


def test_scene_instance_accepts_only_its_linked_scene_model():
    model = scenex_metamodel().model_from_file(MODELS_DIR / "lab.scenex")
    graph = create_scenex_model_graph(model)
    scene_instance = model.scene_insts[0]
    scene_model = SceneModel(graph, scene_instance.scene.uri)

    parsed = SceneInstanceModel(
        scene_instance.uri,
        graph,
        scene_model=scene_model,
    )
    assert parsed.scene_model is scene_model

    wrong_scene_id = URIRef("https://example.test/wrong-scene")
    graph.add((wrong_scene_id, RDF.type, URI_BDD_TYPE_SCENE))
    wrong_scene = SceneModel(graph, wrong_scene_id)
    with pytest.raises(ValueError, match="not supplied scene"):
        SceneInstanceModel(
            scene_instance.uri,
            graph,
            scene_model=wrong_scene,
        )


def _parse_example_scene(index=0, loaders=None):
    model = scenex_metamodel().model_from_file(MODELS_DIR / "lab.scenex")
    scene_instance = model.scene_insts[index]
    return SceneInstanceModel(
        scene_instance.uri,
        create_scenex_model_graph(model),
        loaders=loaders,
    )


def test_scene_parser_loads_modelled_objects_and_agents():
    model = scenex_metamodel().model_from_file(MODELS_DIR / "lab.scenex")
    scene_instance = model.scene_insts[0]
    graph = create_scenex_model_graph(model)
    parsed = SceneInstanceModel(scene_instance.uri, graph)

    assert parsed.models == {}
    assert parsed.scene_model.id == scene_instance.scene.uri
    box = next(
        modelled.obj for modelled in scene_instance.modelled_objs if modelled.obj.name == "box1"
    )
    panda = next(
        modelled.agn for modelled in scene_instance.modelled_agns if modelled.agn.name == "panda"
    )
    assert parsed.object_models[box.uri]
    assert parsed.agent_models[panda.uri]
    assert not hasattr(parsed, "element_loader")
    assert not hasattr(parsed, "mapping_loader")
    assert not hasattr(parsed, "workspace_models")

    ros_model = next(
        elem_model
        for modelled in scene_instance.modelled_objs
        for elem_model in modelled.models
        if isinstance(elem_model.model_spec, PackagePath) and elem_model.model_spec.kind == "ros"
    )
    location = graph.value(graph.value(ros_model.uri, DCTERMS.source), PROV.atLocation)
    package = graph.value(location, PROV.atLocation)
    assert package == URIRef("pkg:ros/test_pkg")
    assert (package, RDF.type, URI_ROS_TYPE_PACKAGE) in graph
    assert str(graph.value(package, SDO.name)) == "test_pkg"
    assert str(graph.value(location, URI_PROV_EXT_PRED_REL_PATH)) == "assets/table.xml"


def test_scene_instance_resolves_modelled_elements_and_workspace_targets(monkeypatch):
    parsed = _parse_example_scene()
    object_id = next(iter(parsed.object_models))
    agent_id = next(iter(parsed.agent_models))
    workspace_id = next(iter(parsed.scene_model.workspaces))

    assert parsed.resolve_modelled_element_id(object_id) == object_id
    assert parsed.resolve_modelled_element_id(agent_id) == agent_id
    assert parsed.resolve_modelled_element_id(URIRef("urn:test:missing")) is None

    monkeypatch.setattr(parsed.scene_model, "iter_workspace_objects", lambda _: iter([object_id]))
    assert parsed.resolve_modelled_element_id(workspace_id) == object_id

    other_object_id = next(obj_id for obj_id in parsed.object_models if obj_id != object_id)
    monkeypatch.setattr(
        parsed.scene_model,
        "iter_workspace_objects",
        lambda _: iter([object_id, other_object_id]),
    )
    with pytest.raises(ValueError, match="2 modelled objects"):
        parsed.resolve_modelled_element_id(workspace_id)


def test_element_configuration_stays_on_its_resource():
    model = scenex_metamodel().model_from_file(MODELS_DIR / "lab.scenex")
    scene_instance = model.scene_insts[0]
    graph = create_scenex_model_graph(model)
    table = next(modelled for modelled in scene_instance.modelled_objs if len(modelled.models) > 1)
    first, second = table.models
    graph.add((first.uri, URI_EXEC_PRED_HAS_CONFIG, Literal('{"enabled": true}')))

    parsed = SceneInstanceModel(scene_instance.uri, graph)
    assert parsed.object_models[table.obj.uri][first.uri].get_attr(URI_EXEC_PRED_HAS_CONFIG) == {
        "enabled": True
    }

    graph.add((second.uri, URI_EXEC_PRED_HAS_CONFIG, Literal("{}")))
    with pytest.raises(ValueError, match="multiple model configurations"):
        SceneInstanceModel(scene_instance.uri, graph)


def test_scene_instances_keep_models_out_of_supplied_scene():
    model = scenex_metamodel().model_from_str(
        """import "lab.scene"
scene inst (ns=scene_lab_mjc) first {
    scene: <pickplace_scene>
    obj <pickplace_objects.box1> {
        model first-box as mjcf { sys path = "/tmp/first-box.xml" }
    }
    obj <ws_objects.container_1> {
        model first-variable as mjcf { sys path = "/tmp/first-variable.xml" }
    }
}
scene inst (ns=scene_lab_mjc) second {
    scene: <pickplace_scene>
    obj <pickplace_objects.box1> {
        model second-box as mjcf { sys path = "/tmp/second-box.xml" }
    }
    obj <ws_objects.container_1> {
        model second-variable as mjcf { sys path = "/tmp/second-variable.xml" }
    }
}
""",
        file_name=str(MODELS_DIR / "isolated_instances.scenex"),
    )
    graph = create_scenex_model_graph(model)
    scene = SceneModel(graph, model.scene_insts[0].scene.uri)
    box_id = model.scene_insts[0].modelled_objs[0].obj.uri
    variable_id = model.scene_insts[0].modelled_objs[1].obj.uri

    first = SceneInstanceModel(model.scene_insts[0].uri, graph, scene_model=scene)
    second = SceneInstanceModel(model.scene_insts[1].uri, graph, scene_model=scene)

    assert box_id in scene.objects
    assert variable_id not in scene.objects
    assert first.object_models[box_id] is not second.object_models[box_id]
    assert first.object_models[variable_id] is not second.object_models[variable_id]
    assert set(first.object_models[box_id]) != set(second.object_models[box_id])
    assert set(first.object_models[variable_id]) != set(second.object_models[variable_id])


def test_scene_parser_loads_mappings_and_resolves_element_roots():
    model = scenex_metamodel().model_from_file(MODELS_DIR / "lab.scenex")
    scene_instance = model.scene_insts[0]
    graph = create_scenex_model_graph(model)
    parsed = SceneInstanceModel(scene_instance.uri, graph)

    box = next(
        modelled.obj for modelled in scene_instance.modelled_objs if modelled.obj.name == "box1"
    )
    panda = next(
        modelled.agn for modelled in scene_instance.modelled_agns if modelled.agn.name == "panda"
    )
    box_resource, box_mapping, box_root = parsed.resolve_element_root_frame(
        box.uri, {URI_MJCF_MUJOCO}, graph
    )
    assert "box1-mjc" in str(box_resource.id)
    assert box_mapping.entity == "root"
    assert str(box_root.id).endswith("lab_graph/box1_body/box1_root")

    _, _, panda_root = parsed.resolve_element_root_frame(panda.uri, {URI_MJCF_MUJOCO}, graph)
    assert str(panda_root.id).endswith("panda_tree/panda_base_body/base_link")
    assert parsed.resolve_element_root_frame(URIRef("urn:test:missing"), set(), graph) is None
    assert parsed.resolve_element_root_frame(box.uri, {URI_USD_STAGE}, graph) is None

    arm_gripper = next(
        modelled.agn
        for modelled in scene_instance.modelled_agns
        if modelled.agn.name == "arm1_gripper"
    )
    with pytest.raises(ValueError, match="ambiguous compatible resources"):
        parsed.resolve_element_root_frame(arm_gripper.uri, {URI_MJCF_MUJOCO}, graph)


def test_modelled_object_references_one_body_in_scene_model(tmp_path):
    scene_path = tmp_path / "shared.scene"
    scene_path.write_text(
        'ns n="https://example.test/"\n'
        "obj set (ns=n) objects { object container }\n"
        "ws set (ns=n) workspaces { workspace container-ws }\n"
        "agn set (ns=n) agents { agent robot }\n"
        "comp (ns=n) container-comp of ws <workspaces.container-ws> { "
        "obj <objects.container> }\n"
        "scene (ns=n) shared-scene { ws comp <container-comp> agn set <agents> }\n"
    )
    model_path = tmp_path / "shared.scenex"
    model_path.write_text(
        'import "shared.scene"\n'
        'ns x="https://example.test/instance/"\n'
        "scene inst (ns=x) shared-instance {\n"
        "  scene: <shared-scene>\n"
        "  kgraph (ns=x) graph { anchor: <world.root> "
        "body world { frame root {} } body container { frame root {} } }\n"
        '  model stage as usd { sys path = "world.usd" '
        'map body <graph.world> to "world" }\n'
        "  obj <objects.container> { "
        'model <stage> map body <graph.container> to "/World/container" }\n'
        "}\n"
    )

    model = scenex_metamodel().model_from_file(model_path)
    graph = create_scenex_model_graph(model)
    parsed = SceneInstanceModel(model.scene_insts[0].uri, graph)
    workspace_id = model.scene_insts[0].scene.ws_comps[0].ws.uri
    object_id = model.scene_insts[0].modelled_objs[0].obj.uri

    assert parsed.resolve_modelled_element_id(workspace_id) == object_id
    resource, mapping, _ = parsed.resolve_element_root_frame(object_id, {URI_USD_STAGE}, graph)
    assert resource.id == model.scene_insts[0].models[0].uri
    assert (resource.id, RDF.type, URI_ENV_TYPE_OBJ_MODEL) in graph
    assert mapping.entity == "/World/container"


def test_modelled_object_reference_rejects_duplicate_body_mapping(tmp_path):
    scene_path = tmp_path / "shared.scene"
    scene_path.write_text(
        'ns n="https://example.test/" '
        "obj set (ns=n) objects { object container } "
        "agn set (ns=n) agents { agent robot } "
        "scene (ns=n) shared-scene { obj set <objects> agn set <agents> }"
    )
    model_path = tmp_path / "shared.scenex"
    model_path.write_text(
        'import "shared.scene" ns x="https://example.test/instance/" '
        "scene inst (ns=x) shared-instance { scene: <shared-scene> "
        "kgraph (ns=x) graph { anchor: <world.root> "
        "body world { frame root {} } body container { frame root {} } } "
        'model stage as usd { sys path = "world.usd" '
        'map body <graph.world> to "world" '
        'map body <graph.container> to "/World/container" } '
        "obj <objects.container> { model <stage> map body <graph.container> } }"
    )

    with pytest.raises(TextXSemanticError, match="maps 'container' twice"):
        scenex_metamodel().model_from_file(model_path)


def test_scene_parser_rejects_mapping_without_target():
    model = scenex_metamodel().model_from_file(MODELS_DIR / "lab.scenex")
    scene_instance = model.scene_insts[0]
    graph = create_scenex_model_graph(model)
    mapping_id = next(graph.objects(predicate=URI_EXEC_PRED_HAS_MAPPING))
    graph.remove((mapping_id, URI_EXEC_PRED_MAPS, None))

    with pytest.raises(ValueError, match="does not map to an URI"):
        SceneInstanceModel(scene_instance.uri, graph)


def test_modelled_resources_use_custom_loaders_in_order():
    calls = []

    def first(graph, model, **kwargs):
        calls.append(("first", model.id))

    def second(graph, model, **kwargs):
        calls.append(("second", model.id))

    parsed = _parse_example_scene(loaders=[first, second])

    assert calls[::2] == [("first", model_id) for _, model_id in calls[1::2]]
    assert all(name == "second" for name, _ in calls[1::2])
    loaded_ids = {model_id for _, model_id in calls}
    assert all(set(resources) <= loaded_ids for resources in parsed.object_models.values())
    assert all(set(resources) <= loaded_ids for resources in parsed.agent_models.values())
    assert all(
        not resource.has_attr(URI_EXEC_PRED_HAS_MAPPING)
        for resources in (*parsed.object_models.values(), *parsed.agent_models.values())
        for resource in resources.values()
    )


def test_object_set_without_body_mappings_returns_none():
    model = scenex_metamodel().model_from_file(MODELS_DIR / "lab.scenex")
    scene_instance = model.scene_insts[1]
    graph = create_scenex_model_graph(model)
    parsed = SceneInstanceModel(scene_instance.uri, graph)

    assert parsed.models == {}
    assert all(
        not any(
            get_kinematic_mappings(resource, URI_GEOM_TYPE_RIGID_BODY)
            for resource in parsed.object_models[modelled.obj.uri].values()
        )
        for modelled in scene_instance.modelled_objs
    )
    assert all(
        parsed.resolve_element_root_frame(modelled.obj.uri, {URI_MJCF_MUJOCO}, graph) is None
        for modelled in scene_instance.modelled_objs
    )


def test_scene_parser_accepts_scene_without_models():
    model = scenex_metamodel().model_from_str(
        """import "lab.scene"
scene inst (ns=scene_lab_mjc) empty_scene {
    scene: <pickplace_scene>
}
""",
        file_name=str(MODELS_DIR / "empty_scene.scenex"),
    )

    graph = create_scenex_model_graph(model)
    parsed = SceneInstanceModel(model.scene_insts[0].uri, graph)

    assert parsed.models == {}
    assert parsed.object_models == {}
    assert parsed.agent_models == {}


def test_shared_workspace_composition_is_rejected(tmp_path):
    model_path = tmp_path / "shared_workspace.scene"
    model_path.write_text(
        """ns n = "https://example.test/"

obj set (ns=n) objs { object cup }
ws set (ns=n) wss { workspace root, workspace a, workspace b, workspace shared }
agn set (ns=n) agns { agent robot }

comp (ns=n) shared_comp of ws <wss.shared> {
    obj <objs.cup>
}
comp (ns=n) a_comp of ws <wss.a> {
    ws comp <shared_comp>
}
comp (ns=n) b_comp of ws <wss.b> {
    ws comp <shared_comp>
}
comp (ns=n) root_comp of ws <wss.root> {
    ws comp <a_comp>
    ws comp <b_comp>
}
scene (ns=n) dag_scene {
    obj set <objs>
    ws set <wss>
    ws comp <root_comp>
    agn set <agns>
}
"""
    )

    model = scene_metamodel().model_from_file(model_path)
    with pytest.raises(RuntimeError, match="Shared or cyclic workspace compositions"):
        create_scene_model_graph(model)


def test_agent_kinematics_attach_to_bodies_in_one_model_file(tmp_path):
    (tmp_path / "robot.scene").write_text(
        """ns n = "https://example.test/"
agn set (ns=n) agents { agent robot }
scene (ns=n) lab { agn set <agents> }
"""
    )
    model_path = tmp_path / "lab.scenex"
    model_path.write_text(
        """import "robot.scene"

ns nx = "https://example.test/x/"
ktree (ns=nx) arm { root: <arm_base.arm_root> body arm_base { frame arm_root { } } joints { } }
ktree (ns=nx) gripper { root: <grip_base.grip_root> body grip_base { frame grip_root { } } joints { } }

scene inst (ns=nx) si {
    scene: <lab>
    agn <agents.robot> {
        model arm-in-scene as mjcf {sys path = "robot.xml" map tree <arm> to "arm_body" }
        model gripper-in-scene as mjcf {sys path = "robot.xml" map tree <gripper> to "gripper_body" }
    }
}
"""
    )

    graph = create_scenex_model_graph(scenex_metamodel().model_from_file(model_path))

    nx = Namespace("https://example.test/x/")
    # `entity` hangs off the mapping, not the model: one file may map several trees.
    for model_name, tree, entity in (
        ("si/robot/arm-in-scene", nx.arm, "arm_body"),
        ("si/robot/gripper-in-scene", nx.gripper, "gripper_body"),
    ):
        [mapping] = list(graph.objects(nx[model_name], URI_EXEC_PRED_HAS_MAPPING))
        assert (mapping, URI_EXEC_PRED_MAPS, tree) in graph
        assert (mapping, URI_EXEC_PRED_MODEL_ENTITY, Literal(entity)) in graph
    arm = graph.value(nx["si/robot/arm-in-scene"], DCTERMS.source)
    assert isinstance(arm, URIRef)
    assert get_file_path(graph, arm) == (model_path.parent / "robot.xml").resolve()
