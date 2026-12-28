# SPDX-License-Identifier: MPL-2.0
"""The kinematics read back out of the graph a scene model emits."""

from pathlib import Path

import numpy as np
import pytest
from rdf_utils.constraints import ConstraintViolation
from rdf_utils.models.geom_coord import (
    get_coord_vectorxyz,
    get_transform_between_frames,
    set_coord_vectorxyz,
)
from rdf_utils.models.vocab import (
    URI_DISTRIB_TYPE_SAMPLED_QUANTITY,
    URI_DYN_PRED_OF_BODY,
    URI_EXEC_PRED_HAS_KINEMATICS,
    URI_EXEC_PRED_MAPS,
    URI_EXEC_PRED_MODEL_ENTITY,
    URI_GEOM_PRED_ALPHA,
    URI_GEOM_PRED_BETA,
    URI_GEOM_PRED_GAMMA,
    URI_GEOM_PRED_OF_POSE,
    URI_GEOM_PRED_X,
    URI_GEOM_PRED_Y,
    URI_GEOM_PRED_Z,
    URI_KC_EXT_PRED_OF_JOINT,
    URI_KC_EXT_TYPE_FIXED_JOINT,
    URI_KC_EXT_TYPE_JOINT_LIMIT,
    URI_KC_PRED_BETWEEN_ATTACHMENTS,
    URI_KC_PRED_JOINTS,
    URI_KC_STAT_JNT_POSITION,
    URI_KC_TYPE_JOINT,
)
from rdflib import RDF, Literal, URIRef
from scipy.spatial.transform import RigidTransform

from scene_dsl.dot import create_dot
from scene_dsl.gens import kdl_header
from scene_dsl.kdl_tree import build_kdl_trees
from scene_dsl.langs import scenex_metamodel
from scene_dsl.rdf.scenex import create_scenex_model_graph
from scene_dsl.rdf_parser.kinematics import (
    RevoluteJointModel,
    kinematic_graphs,
    kinematic_trees,
    resolve_pose,
)
from scene_dsl.rdf_parser.scenex import SceneInstanceModel

from .test_common import write_example_scene

# An arm carrying a tool: two trees, and a third composing them over a fixed joint.
SCENEX = """import "example.scene"

ns n = "https://example.test/"

ktree (ns=n) arm {{ root: <base.base_origin>
    body base {{
        frame base_origin {{ }}
        frame j1_anchor {{
            pose j1_anchor_in_base {{
                wrt: <base.base_origin>
                xyz: (0, 0, 0.15) m
                orientation: euler {{ axes: xyz extrinsic angles: (180, 0, 0) unit: deg }}
            }}
        }}
    }}
    body link1 {{
        frame link1_origin {{ }}
        frame tcp {{
            pose tcp_in_link1 {{
                wrt: <link1.link1_origin>
                xyz: (0, 0, 0.4) m
                orientation: euler {{ angles: (0, 0, 0) unit: rad }}
            }}
        }}
        frame marker {{
            pose marker_in_link1 {{
                wrt: <link1.link1_origin>
                xyz: (0.1, 0, 0) m
                orientation: euler {{ angles: (0, 0, 0) unit: rad }}
            }}
        }}
    }}
    joints {{
        revolute j1 {{
            parent: <base.j1_anchor>.z
            child: <link1.link1_origin>.z
            polarity: PositivePolarity
        }}
        serial {{ root: <base.base_origin> tip: <link1.tcp> }}
    }}
}}

ktree (ns=n) tool {{ root: <tool_base.tool_origin>
    body tool_base {{
        frame tool_origin {{ }}
        inertia {{
            frame: <tool_origin>
            mass: 0.5 kg
            inertia-matrix: ((0.002, 0.0, 0.0), (0.0, 0.003, 0.0), (0.0, 0.0, 0.004)) kg*m^2
        }}
    }}
    body tool_tip {{
        frame tool_tip_origin {{
            pose tip_in_tool {{
                wrt: <tool_base.tool_origin>
                xyz: (0, 0, 5) cm
                orientation: euler {{ angles: (0, 0, 0) unit: rad }}
            }}
        }}
        inertia {{
            frame: <tool_tip_origin>
            mass: 0.1 kg
            inertia-matrix: ((1e-4, 0.0, 0.0), (0.0, 1e-4, 0.0), (0.0, 0.0, 1e-4)) kg*m^2
        }}
    }}
    joints {{
        fixed tip_on_base {{
            parent: <tool_base.tool_origin>
            child: <tool_tip.tool_tip_origin>
        }}
    }}
}}

ktree (ns=n) arm_tool {{ root: <arm.base.base_origin>
    tree <arm>
    tree <tool>
    joints {{
        fixed tool_on_arm {{
            parent: <arm.link1.tcp>
            child: <tool.tool_base.tool_origin>
        }}
        serial {{ root: <arm.base.base_origin> tip: <tool.tool_tip.tool_tip_origin> }}
    }}
}}

scene inst (ns=n) sx {{
    scene: <s>

    kgraph (ns=n) lab {{ anchor: <arm_tool.arm.base.base_origin> tree <arm_tool> }}

    model arm_model as {kind} {{
        sys path = 'arm.model'
        map tree <arm> to "arm"
    }}
}}
"""

MJCF = """<mujoco model="arm">
  <compiler angle="degree" eulerseq="xyz"/>
  <worldbody>
    <body name="link1">
      <inertial mass="0.75" pos="0 0 0.2" euler="0 0 90" diaginertia="0.004 0.005 0.0006"/>
    </body>
  </worldbody>
</mujoco>
"""

URDF = """<robot name="arm">
  <link name="link1">
    <inertial>
      <mass value="0.75"/>
      <origin xyz="0 0 0.2" rpy="0 0 1.5707963267948966"/>
      <inertia ixx="0.004" ixy="0" ixz="0" iyy="0.005" iyz="0" izz="0.0006"/>
    </inertial>
  </link>
</robot>
"""


def _graph(tmp_path: Path, kind: str = "mjcf", model: str = MJCF, scenex: str | None = None):
    """The RDF the scene model emits."""
    write_example_scene(tmp_path)
    (tmp_path / "arm.model").write_text(model)
    (tmp_path / "sx.scenex").write_text(scenex or SCENEX.format(kind=kind))
    scenex_model = scenex_metamodel().model_from_file(str(tmp_path / "sx.scenex"))
    return create_scenex_model_graph(model=scenex_model)


def _parse(tmp_path: Path, kind: str = "mjcf", model: str = MJCF):
    """The trees of the scene, and the graph they were read from."""
    graph = _graph(tmp_path, kind, model)
    return kinematic_trees(graph), graph


def _name(uri: URIRef | None) -> str:
    return str(uri).rsplit("/", 1)[-1]


def _scoped(uri: URIRef) -> str:
    """The tree-qualified name, since every tree names its chain "chain"."""
    return "/".join(str(uri).rsplit("/", 2)[-2:])


def _body(tree, name: str) -> URIRef:
    [uri] = [body for body in tree.bodies if _name(body) == name]
    return uri


def test_only_the_outermost_tree_at_a_root_is_built(tmp_path):
    """The arm and the composing tree are rooted at one body; the composing one holds more."""
    [tree], _ = _parse(tmp_path)

    assert _name(tree.id) == "arm_tool"
    assert _name(tree.root) == "base"
    assert {_name(body) for body in tree.bodies} == {"base", "link1", "tool_base", "tool_tip"}


def test_reaching_a_trees_root_brings_in_its_joints(tmp_path):
    """Nothing states composition: the tool is walked because the fixed joint reaches its root."""
    [tree], _ = _parse(tmp_path)

    assert {_name(joint) for joint in tree.joints} == {"j1", "tool_on_arm", "tip_on_base"}
    assert _name(tree.parent[_body(tree, "tool_base")]) == "link1"
    assert _name(tree.parent_joint[_body(tree, "tool_tip")]) == "tip_on_base"
    # Root outwards: a body never comes before the one carrying it.
    order = [_name(body) for body in tree.topological_order]
    assert order[0] == "base"
    assert order.index("link1") < order.index("tool_base") < order.index("tool_tip")


def test_a_body_belongs_to_the_tree_that_describes_it(tmp_path):
    """What a model file's mapping is written against: the tree, not the one composing it."""
    [tree], _ = _parse(tmp_path)

    trees = {_name(body): _name(tree.defining_tree_by_body[body]) for body in tree.bodies}
    assert trees == {"base": "arm", "link1": "arm", "tool_base": "tool", "tool_tip": "tool"}


def test_a_chain_is_ordered_root_outwards(tmp_path):
    """The graph states a chain's joints as a set; the tree carrying them says in what order."""
    [tree], _ = _parse(tmp_path)
    paths = {_scoped(chain.id): [_name(j) for j in tree.path(chain)] for chain in tree.chains}

    assert paths == {
        "arm/chain": ["j1"],  # the arm's own chain, which lies inside the composing tree
        "arm_tool/chain": ["j1", "tool_on_arm", "tip_on_base"],
    }


def test_a_revolute_joint_states_the_axis_its_attachments_share(tmp_path):
    """Both attachments name the same axis letter; the frames differ, so the vectors do."""
    [tree], _ = _parse(tmp_path)
    joint = tree.joints[next(uri for uri in tree.joints if _name(uri) == "j1")]

    assert isinstance(joint, RevoluteJointModel)
    assert set(joint.axes.values()) == {"z"}
    assert joint.axes[joint.frame_on(_body(tree, "base"))] == "z"


def test_a_revolute_joint_is_continuous_until_a_position_limit_bounds_it(tmp_path):
    [tree], graph = _parse(tmp_path)
    j1 = next(uri for uri in tree.joints if _name(uri) == "j1")
    assert tree.joints[j1].continuous

    limit = URIRef(f"{j1}-limit-position")
    graph.add((limit, RDF.type, URI_KC_EXT_TYPE_JOINT_LIMIT))
    graph.add((limit, RDF.type, URI_KC_STAT_JNT_POSITION))
    graph.add((limit, URI_KC_EXT_PRED_OF_JOINT, j1))
    assert not RevoluteJointModel(j1, graph).continuous


def test_a_body_uses_the_inertia_the_scene_states(tmp_path):
    """Stated about the body's own frame here, so it is taken as it stands."""
    [tree], graph = _parse(tmp_path)
    mass = tree.bodies[_body(tree, "tool_base")].mass_properties(graph, None)

    assert mass.mass == pytest.approx(0.5)
    assert np.allclose(mass.tensor, np.diag((0.002, 0.003, 0.004)))
    assert np.allclose(mass.com, (0.0, 0.0, 0.0))


@pytest.mark.parametrize(("kind", "model"), [("mjcf", MJCF), ("urdf", URDF)])
def test_inertia_absent_from_the_scene_is_read_from_the_mapped_file(tmp_path, kind, model):
    """MJCF angles are degrees unless its compiler says otherwise; URDF rpy is always radians."""
    [tree], graph = _parse(tmp_path, kind=kind, model=model)
    link1 = _body(tree, "link1")
    mapped = SceneInstanceModel(URIRef(f"{NS}sx"), graph).mapped_model(link1, tree)
    mass = tree.bodies[link1].mass_properties(graph, mapped)

    assert mass.mass == pytest.approx(0.75)
    assert np.allclose(mass.com, (0.0, 0.0, 0.2))
    # a quarter turn about z swaps which axis carries which moment
    assert np.allclose(np.diag(mass.tensor), (0.005, 0.004, 0.0006))


def test_a_mapped_file_that_cannot_answer_is_an_error(tmp_path):
    """The arm maps into the file, which describes no body of that name."""
    [tree], graph = _parse(tmp_path)
    base = _body(tree, "base")
    mapped = SceneInstanceModel(URIRef(f"{NS}sx"), graph).mapped_model(base, tree)

    with pytest.raises(ConstraintViolation, match="no body named 'base'"):
        tree.bodies[base].mass_properties(graph, mapped)


def test_a_body_nothing_states_an_inertia_for_is_an_error(tmp_path):
    """A body is matter: the tip states none once its own is dropped, and nothing maps it."""
    graph = _graph(tmp_path)
    tip = URIRef("https://example.test/tool/tool_tip")
    graph.remove((None, URI_DYN_PRED_OF_BODY, tip))
    [tree] = kinematic_trees(graph)
    mapped = SceneInstanceModel(URIRef(f"{NS}sx"), graph).mapped_model(tip, tree)

    with pytest.raises(ConstraintViolation, match="nothing states the inertia"):
        tree.bodies[tip].mass_properties(graph, mapped)


def test_instances_mapping_a_body_to_different_entities_of_one_model_are_rejected(tmp_path):
    scenex = SCENEX.format(kind="mjcf").replace(
        'map tree <arm> to "arm"', 'map tree <arm> to "arm" map body <arm.link1> to "link1"'
    )
    graph = _graph(tmp_path, scenex=scenex)
    trees, instance_id = kinematic_trees(graph), URIRef(f"{NS}sx")
    # with no graph of its own to stand on, the tree belongs to every instance mapping it
    graph.remove((instance_id, URI_EXEC_PRED_HAS_KINEMATICS, None))
    instance = SceneInstanceModel(instance_id, graph)
    assert build_kdl_trees(graph, trees, [instance, SceneInstanceModel(instance_id, graph)])

    [mapping] = graph.subjects(URI_EXEC_PRED_MAPS, URIRef(f"{NS}arm/link1"))
    graph.set((mapping, URI_EXEC_PRED_MODEL_ENTITY, Literal("link2")))
    with pytest.raises(ConstraintViolation, match="different model resources or entities"):
        build_kdl_trees(graph, trees, [instance, SceneInstanceModel(instance_id, graph)])


def test_a_frame_needs_a_pose_to_be_placed_on_its_body(tmp_path):
    """A frame that is not the body's root is somewhere, and the scene has to say where."""
    [tree], graph = _parse(tmp_path)
    base = tree.bodies[_body(tree, "base")]
    [anchor] = [frame for frame in base.frames if _name(frame) == "j1_anchor"]

    root = base.root_frame.id
    assert np.allclose(base.pose_between(anchor, root, graph).translation, (0.0, 0.0, 0.15))
    assert base.pose_between(root, root, graph).translation.tolist() == [0.0, 0.0, 0.0]
    with pytest.raises(ConstraintViolation, match="No pose path from frame"):
        base.pose_between(URIRef(f"{NS}arm/base/nowhere"), root, graph)


MARKER = URIRef("https://example.test/arm/link1/marker")
MARKER_POSE = "https://example.test/arm/link1/marker/marker_in_link1"


def _drop_values(graph, coord: str, predicates) -> None:
    """Take the numbers off the coordinate and leave it to be sampled at start, as a scene states
    a coordinate it gives a distribution."""
    for predicate in predicates:
        graph.remove((URIRef(coord), predicate, None))
    graph.add((URIRef(coord), RDF.type, URI_DISTRIB_TYPE_SAMPLED_QUANTITY))


def test_a_frame_with_no_position_is_reported_unplaced_rather_than_built(tmp_path):
    """A segment needs a transform. Without one the tree reports the frame and what it waits on."""
    graph = _graph(tmp_path)
    _drop_values(
        graph, f"{MARKER_POSE}-position-coord", (URI_GEOM_PRED_X, URI_GEOM_PRED_Y, URI_GEOM_PRED_Z)
    )

    [tree] = build_kdl_trees(
        graph, kinematic_trees(graph), [SceneInstanceModel(URIRef(f"{NS}sx"), graph)]
    )

    assert "arm/link1/marker" not in {segment["name"] for segment in tree["segments"]}
    [unplaced] = tree["unplaced_frames"]
    assert unplaced["name"] == "arm/link1/marker"
    assert unplaced["parent"] == "arm/link1"
    assert unplaced["body"] == "arm/link1"
    assert unplaced["iri"] == str(MARKER)
    assert unplaced["position_coord"] == URIRef(f"{MARKER_POSE}-position-coord")
    assert unplaced["rotation"].as_quat() == pytest.approx([0.0, 0.0, 0.0, 1.0], abs=1e-9)


def test_a_frame_with_neither_position_nor_orientation_is_an_error(tmp_path):
    """Nothing could ever place it, so it is not something a reader can be asked to finish."""
    graph = _graph(tmp_path)
    _drop_values(
        graph, f"{MARKER_POSE}-position-coord", (URI_GEOM_PRED_X, URI_GEOM_PRED_Y, URI_GEOM_PRED_Z)
    )
    _drop_values(
        graph,
        f"{MARKER_POSE}-orientation-coord",
        (URI_GEOM_PRED_ALPHA, URI_GEOM_PRED_BETA, URI_GEOM_PRED_GAMMA),
    )

    with pytest.raises(ConstraintViolation, match="requires orientation sampling"):
        build_kdl_trees(
            graph, kinematic_trees(graph), [SceneInstanceModel(URIRef(f"{NS}sx"), graph)]
        )


def test_kdl_ir_holds_every_placed_frame(tmp_path):
    """Every frame the scene places on a body is a segment, so KDL can reach it by name.

    A frame no chain runs to -- the joint anchor here -- is a fixed leaf of the body that
    carries it, which is what lets a solver ask for its pose at all.
    """
    graph = _graph(tmp_path)
    trees = build_kdl_trees(
        graph, kinematic_trees(graph), [SceneInstanceModel(URIRef(f"{NS}sx"), graph)]
    )

    [tree] = trees
    assert tree["root"] == "arm/base"
    assert tree["cpp_name"] == "arm_tool"
    assert {segment["name"] for segment in tree["segments"]} == {
        "arm/base/j1_anchor",
        "arm/link1",
        "arm/link1/marker",
        "arm/link1/tcp",
        "tool/tool_base",
        "tool/tool_tip",
    }
    link1 = next(segment for segment in tree["segments"] if segment["name"] == "arm/link1")
    assert link1["transform"].translation == pytest.approx((0.0, 0.0, 0.15))
    anchor = next(s for s in tree["segments"] if s["name"] == "arm/base/j1_anchor")
    assert anchor["transform"].translation == pytest.approx((0.0, 0.0, 0.15))
    assert anchor["transform"].rotation.as_quat() == pytest.approx((1.0, 0.0, 0.0, 0.0), abs=1e-9)
    assert anchor["joint"] is None and anchor["inertia"] is None
    j1 = {
        "name": "arm/j1",
        "iri": "https://example.test/arm/j1",
        "local_name": "j1",
        "segment": "arm/link1",
    }
    assert {
        chain["name"]: (chain["root"], chain["tip"], chain["joints"]) for chain in tree["chains"]
    } == {
        "arm/chain": ("arm/base", "arm/link1/tcp", [j1]),
        "arm_tool/chain": ("arm/base", "tool/tool_tip", [j1]),
    }
    assert {chain["name"]: chain["cpp_name"] for chain in tree["chains"]} == {
        "arm/chain": "arm_chain",
        "arm_tool/chain": "arm_tool_chain",
    }

    header = kdl_header(graph, "scene", "scene.scenex")
    assert 'KDL::Segment("arm/link1/tcp"' in header
    assert 'tree.getChain("arm/base", "arm/link1/tcp", *chain)' in header


def test_a_second_path_to_a_body_is_rejected(tmp_path):
    """A tree reaches each of its bodies one way, so a second joint to one is no tree."""
    graph = _graph(tmp_path)
    ns = "https://example.test/"
    duplicate = URIRef(f"{ns}arm/j1_again")
    graph.add((duplicate, RDF.type, URI_KC_TYPE_JOINT))
    graph.add((duplicate, RDF.type, URI_KC_EXT_TYPE_FIXED_JOINT))
    graph.add((duplicate, URI_KC_PRED_BETWEEN_ATTACHMENTS, URIRef(f"{ns}arm/base/j1_anchor")))
    graph.add((duplicate, URI_KC_PRED_BETWEEN_ATTACHMENTS, URIRef(f"{ns}arm/link1/link1_origin")))
    graph.add((URIRef(f"{ns}arm"), URI_KC_PRED_JOINTS, duplicate))

    with pytest.raises(ConstraintViolation, match="cycle or a second path"):
        kinematic_trees(graph)


def test_a_graph_articulating_its_own_bodies_names_that_component(tmp_path):
    """A graph joining bodies of its own names the component they form, no tree rooting
    it. It roots every unattached body, so its joints are reached from one walk of many."""
    write_example_scene(tmp_path)
    (tmp_path / "g.scenex").write_text(
        """import "example.scene"

ns n = "https://example.test/"

scene inst (ns=n) sx {
    scene: <s>
    kgraph (ns=n) g { anchor: <a.a_out>
        body a { frame a_out { } }
        body b { frame b_in { } }
        body placed { frame placed_root { } }
        joints { fixed a_to_b { parent: <a.a_out> child: <b.b_in> } }
    }
}
"""
    )
    scenex = scenex_metamodel().model_from_file(str(tmp_path / "g.scenex"))
    graph = create_scenex_model_graph(model=scenex)
    [kgraph] = kinematic_graphs(graph)

    [tree] = kgraph.trees
    assert _name(tree.id) == "g"
    assert _name(tree.root) == "a"
    assert _name(tree.root_frame.id) == "a_out"
    assert {_name(body) for body in tree.bodies} == {"a", "b"}

    # A body nothing joins is placed, not articulated, so no component is named for it.
    assert [_name(body) for body in kgraph.free_bodies] == ["placed"]
    assert kgraph.trees_under_graph == ()


def test_the_generated_header_compiles(tmp_path):
    """The template writes C++, so the check that it is C++ is a compiler.

    Skipped where no compiler or no KDL is installed, which is what the rest of the suite
    assumes: everything above this reads the header as data.
    """
    import shutil
    import subprocess

    compiler = shutil.which("g++") or shutil.which("clang++")
    includes = [Path(base) for base in ("/usr/include", "/usr/local/include")]
    kdl = next((base for base in includes if (base / "kdl" / "tree.hpp").is_file()), None)
    # KDL's solver headers include Eigen by its own name, which is not on the default path.
    eigen = next((base / "eigen3" for base in includes if (base / "eigen3").is_dir()), None)
    if compiler is None or kdl is None or eigen is None:
        pytest.skip("needs a C++ compiler, the KDL headers and Eigen")

    header = tmp_path / "scene.kdl.hpp"
    header.write_text(kdl_header(_graph(tmp_path), "scene", "sx.scenex"))
    # Every function is inline, so a translation unit including it twice must still link.
    main = tmp_path / "main.cpp"
    main.write_text(
        '#include "scene.kdl.hpp"\n'
        '#include "scene.kdl.hpp"\n'
        "#include <cmath>\n"
        "#include <kdl/jntarray.hpp>\n"
        "#include <kdl/treefksolverpos_recursive.hpp>\n"
        "int main() {\n"
        "  KDL::Tree tree;\n"
        "  KDL::Chain chain;\n"
        "  if (!(scene::make_tree_arm_tool(&tree) &&\n"
        "        scene::make_chain_arm_tool_chain(tree, &chain) &&\n"
        "        scene::kIris.size() > 0)) return 1;\n"
        "  KDL::TreeFkSolverPos_recursive fk(tree);\n"
        "  KDL::JntArray q(tree.getNrOfJoints());\n"
        "  KDL::Frame anchor;\n"
        '  if (fk.JntToCart(q, anchor, "arm/base/j1_anchor") < 0) return 1;\n'
        "  if (std::abs(anchor.p.z() - 0.15) > 1e-9) return 1;\n"
        "  return 0;\n"
        "}\n"
    )
    built = subprocess.run(
        [
            compiler,
            "-std=c++17",
            "-I",
            str(kdl),
            "-I",
            str(eigen),
            str(main),
            "-o",
            str(tmp_path / "main"),
            "-lorocos-kdl",
        ],
        capture_output=True,
        text=True,
        cwd=tmp_path,
        check=False,
    )
    assert built.returncode == 0, built.stderr
    assert subprocess.run([str(tmp_path / "main")], cwd=tmp_path, check=False).returncode == 0


def test_a_chain_places_every_frame_it_reaches(tmp_path):
    """A consumer resolves a frame while generating, so the chain says where each one sits.

    Every placed frame is a segment of the tree; this table is the chain's own numbering of
    the ones it reaches, since a solver taking segment indices cannot take a name.
    """
    graph = _graph(tmp_path)
    trees = build_kdl_trees(
        graph, kinematic_trees(graph), [SceneInstanceModel(URIRef(f"{NS}sx"), graph)]
    )
    chain = next(c for c in trees[0]["chains"] if c["name"] == "arm/chain")

    anchor = "https://example.test/arm/base/j1_anchor"
    assert chain["frames"][anchor]["index"] == 0
    assert chain["frames"][anchor]["offset"].translation == pytest.approx((0.0, 0.0, 0.15))
    # The body's own root frame is where the segment already is.
    assert chain["frames"]["https://example.test/arm/base/base_origin"]["offset"] is None
    assert chain["bodies"]["https://example.test/arm/base"] == 0
    assert chain["tip_index"] == len(_chain_segment_names(trees[0], chain))


def test_a_frames_offset_is_the_leaf_the_tree_holds_for_it(tmp_path):
    """One representation: the chain's offset for a frame is the transform of that
    frame's own segment, not a second reading of the graph."""
    graph = _graph(tmp_path)
    [tree] = build_kdl_trees(
        graph, kinematic_trees(graph), [SceneInstanceModel(URIRef(f"{NS}sx"), graph)]
    )
    transforms = {segment["name"]: segment["transform"] for segment in tree["segments"]}
    chain = next(c for c in tree["chains"] if c["name"] == "arm_tool/chain")

    tcp = "https://example.test/arm/link1/tcp"
    assert chain["frames"][tcp]["offset"] == transforms["arm/link1/tcp"]
    # The same frame is that chain's tip, so there it is a segment and carries no offset.
    arm = next(c for c in tree["chains"] if c["name"] == "arm/chain")
    assert arm["frames"][tcp] == {"index": arm["tip_index"], "offset": None}


def _chain_segment_names(tree, chain) -> list:
    """The segments between the chain's root and its tip, walked the way KDL slices them."""
    parent = {segment["name"]: segment["parent"] for segment in tree["segments"]}
    walked, current = [], chain["tip"]
    while current != chain["root"]:
        walked.append(current)
        current = parent[current]
    return walked


NS = "https://example.test/"


def test_a_tree_holds_what_it_and_the_trees_it_composes_describe(tmp_path):
    """Membership follows the nesting the walk found, the composing tree holding the others."""
    [tree], _ = _parse(tmp_path)
    arm, tool, arm_tool = (URIRef(f"{NS}{name}") for name in ("arm", "tool", "arm_tool"))
    link1, tool_tip = _body(tree, "link1"), _body(tree, "tool_tip")
    tool_on_arm = URIRef(f"{NS}arm_tool/tool_on_arm")

    assert tree.holds(arm, link1) and tree.holds(arm_tool, link1)
    assert not tree.holds(tool, link1)
    assert tree.holds(tool, tool_tip) and not tree.holds(arm, tool_tip)
    # the joint joining two trees is declared by the one composing them, and held by no other
    assert tree.holds(arm_tool, tool_on_arm) and not tree.holds(tool, tool_on_arm)
    assert tree.holds(arm_tool, tool) and tree.holds(tool, tool) and not tree.holds(tool, arm_tool)


def test_a_frame_is_placed_through_fixed_joints_but_not_a_moving_one(tmp_path):
    [tree], graph = _parse(tmp_path)
    tool_tip = URIRef(f"{NS}tool/tool_tip/tool_tip_origin")

    tcp = URIRef(f"{NS}arm/link1/tcp")
    pose = tree.pose_through_fixed_joints(tool_tip, URIRef(f"{NS}arm/link1/link1_origin"), graph)
    assert np.allclose(pose.translation, (0.0, 0.0, 0.45))
    base_origin = URIRef(f"{NS}arm/base/base_origin")
    assert tree.pose_through_fixed_joints(tool_tip, base_origin, graph) is None
    # the anchor is on the base, across the arm's revolute joint
    [kgraph] = kinematic_graphs(graph, [tree])
    assert kgraph.pose_between(tool_tip, kgraph.anchor.id) is None
    assert np.allclose(kgraph.pose_between(tool_tip, tcp).translation, (0.0, 0.0, 0.05))


def test_a_fixed_joint_without_a_stated_pose_gets_the_identity(tmp_path):
    [tree], graph = _parse(tmp_path)
    tool_on_arm = URIRef(f"{NS}arm_tool/tool_on_arm")
    pose = URIRef(f"{tool_on_arm}-pose")
    tcp, tool_origin = URIRef(f"{NS}arm/link1/tcp"), URIRef(f"{NS}tool/tool_base/tool_origin")

    assert tree.joints[tool_on_arm].poses == {pose}
    transform = get_transform_between_frames(tool_origin, tcp, graph)
    assert np.allclose(transform.as_matrix(), np.eye(4))

    graph.remove((pose, None, None))
    with pytest.raises(ConstraintViolation, match="states no pose between its attachment frames"):
        kinematic_trees(graph)


def test_a_fixed_joint_keeps_the_pose_its_frames_state(tmp_path):
    [tree] = kinematic_trees(_graph(tmp_path, scenex=RIG))
    for joint, pose in (
        ("rig/camera_on_mount", BRACKET_IN_MOUNT),
        ("rig/flash_on_camera", "rig/flash/flash_origin/flash_in_lens"),
    ):
        assert tree.joints[URIRef(f"{NS}{joint}")].poses == {URIRef(f"{NS}{pose}")}


def test_a_fixed_joint_rejects_a_pose_stated_through_other_frames(tmp_path):
    scenex = RIG.replace("frame camera_origin { }", "frame camera_origin { MOVED }")
    scenex = scenex.replace(f"pose bracket_in_mount {{ wrt: <mount.mount_origin> {STATED} }}", "")
    scenex = scenex.replace(
        "MOVED", f"pose camera_in_mount {{ wrt: <mount.mount_origin> {STATED} }}"
    )
    with pytest.raises(ValueError, match="rig/camera_on_mount'.* only stated through other frames"):
        _graph(tmp_path, scenex=scenex)


def test_a_tree_the_graph_mounts_on_another_sits_under_the_graph(tmp_path):
    scenex = """import "example.scene"

ns n = "https://example.test/"

ktree (ns=n) table { root: <top.top_origin> body top { frame top_origin { } } joints { } }
ktree (ns=n) lamp { root: <foot.foot_origin> body foot { frame foot_origin { } } joints { } }

scene inst (ns=n) sx {
    scene: <s>
    kgraph (ns=n) g { anchor: <table.top.top_origin> tree <table> tree <lamp>
        joints { fixed lamp_on_table {
            parent: <table.top.top_origin> child: <lamp.foot.foot_origin> } }
    }
}
"""
    graph = _graph(tmp_path, scenex=scenex)
    [kgraph] = kinematic_graphs(graph)
    assert [_name(tree.id) for tree in kgraph.trees_under_graph] == ["table", "lamp"]
    assert 'subgraph "cluster_g/lamp"' in create_dot(graph)


def test_a_mount_is_the_fixed_joint_a_body_hangs_by(tmp_path):
    graph = _graph(tmp_path)
    [kgraph] = kinematic_graphs(graph)
    [tree] = kgraph.trees

    mount = kgraph.mount(_body(tree, "tool_base"))
    assert mount.parent_body == _body(tree, "link1")
    assert (_name(mount.frame_on_parent_body), _name(mount.frame_on_mounted_body)) == (
        "tcp",
        "tool_origin",
    )
    # hung by a moving joint, or by none
    assert kgraph.mount(_body(tree, "link1")) is None
    assert kgraph.mount(_body(tree, "base")) is None


def test_joint_requires_explicit_fixed_or_revolute_type(tmp_path):
    graph = _graph(tmp_path)
    fixed_joints = set(graph.subjects(RDF.type, URI_KC_EXT_TYPE_FIXED_JOINT))
    assert {_name(joint) for joint in fixed_joints} == {"tip_on_base", "tool_on_arm"}

    graph.remove((URIRef(f"{NS}tool/tip_on_base"), RDF.type, URI_KC_EXT_TYPE_FIXED_JOINT))
    with pytest.raises(ConstraintViolation, match="must be typed as FixedJoint or RevoluteJoint"):
        kinematic_trees(graph)


STATED = (
    "xyz: (0.1, 0, 0.2) m orientation: euler { axes: xyz extrinsic angles: (90, 0, 30) unit: deg }"
)


def test_invalid_coordinate_validation_is_deferred_until_pose_resolution(tmp_path):
    graph = _graph(tmp_path)
    graph.remove((URIRef(f"{MARKER_POSE}-coord"), URI_GEOM_PRED_OF_POSE, None))
    [tree] = kinematic_trees(graph)
    link1 = tree.bodies[_body(tree, "link1")]
    root = link1.root_frame.id

    indexed = (graph, link1.poses, link1.pose_coords, link1.sampled_coords)
    tcp = resolve_pose(URIRef(f"{NS}arm/link1/tcp"), root, *indexed)
    assert np.allclose(tcp.translation, (0, 0, 0.4))
    with pytest.raises(ConstraintViolation, match="exactly one selected coordinate, found 0"):
        resolve_pose(MARKER, root, *indexed)


XYZ = (URI_GEOM_PRED_X, URI_GEOM_PRED_Y, URI_GEOM_PRED_Z)


def test_shared_sampling_cache_invalidation(tmp_path):
    graph = _graph(tmp_path)
    _drop_values(graph, f"{MARKER_POSE}-position-coord", XYZ)
    [tree] = kinematic_trees(graph)
    [kgraph] = kinematic_graphs(graph, [tree])
    link1 = tree.bodies[_body(tree, "link1")]
    root = link1.root_frame.id

    indexed = (graph, link1.poses, link1.pose_coords, link1.sampled_coords)
    [coord] = resolve_pose(MARKER, root, *indexed)
    set_coord_vectorxyz(coord.position_coord, (0.2, 0.0, 0.0), graph)
    assert kgraph.pose_between(MARKER, root) == [coord]
    kgraph.sampled_coords.pop(coord.id, None)
    assert np.allclose(resolve_pose(MARKER, root, *indexed).translation, (0.2, 0, 0))

    _drop_values(graph, f"{MARKER_POSE}-position-coord", XYZ)
    link1.sampled_coords.pop(coord.id, None)
    assert kgraph.pose_between(MARKER, root) == [coord]


# A camera attached to a mount through a fixed joint.
# The flash is fixed to the camera, and the door has a revolute joint and a pose at one position.
# The world frame is posed relative to the camera's lens frame.
RIG = """import "example.scene"

ns n = "https://example.test/"

ktree (ns=n) rig { root: <mount.mount_origin>
    body mount { frame mount_origin { } }
    body camera {
        frame camera_origin { }
        frame bracket {
            pose bracket_in_mount { wrt: <mount.mount_origin> STATED }
            pose bracket_in_camera { wrt: <camera.camera_origin> STATED }
        }
        frame lens { pose lens_in_camera { wrt: <camera.camera_origin> STATED } }
    }
    body flash {
        frame flash_origin { pose flash_in_lens { wrt: <camera.lens> STATED } }
        frame tag { }
    }
    body door { frame door_origin { pose door_in_mount { wrt: <mount.mount_origin> STATED } } }
    joints {
        fixed camera_on_mount { parent: <mount.mount_origin> child: <camera.bracket> }
        fixed flash_on_camera { parent: <camera.lens> child: <flash.flash_origin> }
        revolute hinge { parent: <mount.mount_origin>.z child: <door.door_origin>.z
            polarity: PositivePolarity }
    }
}

scene inst (ns=n) sx {
    scene: <s>
    kgraph (ns=n) g { anchor: <world.root> tree <rig>
        body world {
            frame root { pose root_in_lens { wrt: <rig.camera.lens> STATED } }
            frame shelf {
                pose shelf_in_root { wrt: <world.root> STATED }
                pose shelf_in_tag { wrt: <rig.flash.tag> STATED }
            }
        }
        body wall { frame wall_origin { pose wall_in_mount { wrt: <rig.mount.mount_origin> STATED } } }
        body knob { frame knob_origin { pose knob_in_door { wrt: <rig.door.door_origin> STATED } } }
    }
}
""".replace("STATED", STATED)
BRACKET_IN_MOUNT = "rig/camera/bracket/bracket_in_mount"
CAMERA_POSES = [
    BRACKET_IN_MOUNT,
    "rig/camera/bracket/bracket_in_camera",
    "rig/camera/lens/lens_in_camera",
]


@pytest.mark.parametrize(
    ("of_frame", "wrt_frame", "required"),
    [
        ("rig/flash/flash_origin", "rig/camera/lens", []),
        ("rig/mount/mount_origin", "g/world/root", CAMERA_POSES),
        ("rig/flash/tag", "g/wall/wall_origin", CAMERA_POSES[::-1]),
    ],
)
def test_pose_between_requires_only_coordinates_on_selected_path(
    tmp_path, of_frame, wrt_frame, required
):
    graph, complete = _graph(tmp_path, scenex=RIG), _graph(tmp_path, scenex=RIG)
    of_frame, wrt_frame = URIRef(f"{NS}{of_frame}"), URIRef(f"{NS}{wrt_frame}")
    for pose in CAMERA_POSES:
        _drop_values(graph, f"{NS}{pose}-position-coord", XYZ)
    [kgraph] = kinematic_graphs(graph)

    if required:
        coords = kgraph.pose_between(of_frame, wrt_frame)
        assert [coord.relation.id for coord in coords] == [URIRef(f"{NS}{p}") for p in required]
        for coord in coords:
            values = get_coord_vectorxyz(coord.position_coord, complete)
            set_coord_vectorxyz(coord.position_coord, values, graph)
            kgraph.sampled_coords.pop(coord.id, None)
    expected = get_transform_between_frames(of_frame, wrt_frame, complete, reverse=True)
    pose = kgraph.pose_between(of_frame, wrt_frame)
    assert np.allclose(pose.as_matrix(), expected.as_matrix())


def test_pose_between_takes_the_shortest_permitted_path(tmp_path):
    wall_in_root = f"pose wall_in_root {{ wrt: <world.root> {STATED} }}"
    scenex = RIG.replace("pose wall_in_mount", f"{wall_in_root} pose wall_in_mount")
    graph = _graph(tmp_path, scenex=scenex)
    _drop_values(graph, f"{NS}g/wall/wall_origin/wall_in_mount-position-coord", XYZ)
    [kgraph] = kinematic_graphs(graph)
    wall, mount = URIRef(f"{NS}g/wall/wall_origin"), URIRef(f"{NS}rig/mount/mount_origin")

    [coord] = kgraph.pose_between(wall, mount)
    assert _name(coord.relation.id) == "wall_in_mount"
    others = kgraph.permitted_poses - {coord.relation.id}
    assert isinstance(kgraph.pose_between(wall, mount, relations=others), RigidTransform)
    assert kgraph.pose_between(wall, mount, relations=set()) is None

    outside = URIRef(f"{NS}elsewhere")
    assert kgraph.pose_between(outside, outside) is None
    assert np.allclose(kgraph.pose_between(wall, wall).as_matrix(), np.eye(4))


def test_a_free_body_does_not_bridge_a_moving_joint(tmp_path):
    """The knob is posed relative to the moving door and to the mount the door is hinged on."""
    knob_in_mount = f"pose knob_in_mount {{ wrt: <rig.mount.mount_origin> {STATED} }}"
    scenex = RIG.replace("pose knob_in_door", f"{knob_in_mount} pose knob_in_door")
    graph = _graph(tmp_path, scenex=scenex)
    [kgraph] = kinematic_graphs(graph)
    knob, door, mount = (
        URIRef(f"{NS}{name}")
        for name in ("g/knob/knob_origin", "rig/door/door_origin", "rig/mount/mount_origin")
    )

    assert kgraph.pose_between(knob, door) is not None
    assert kgraph.pose_between(knob, mount) is not None
    assert kgraph.pose_between(door, mount) is None
    assert kgraph.pose_between(door, mount, relations=set(kgraph.pose_coords)) is None
    # door_in_mount relates frames of two bodies, so it is no pose of the door's
    assert kgraph.trees[0].bodies[URIRef(f"{NS}rig/door")].poses == set()

    # the moving joint is found before the invalid coordinate on the path is read
    coord = URIRef(f"{knob}/knob_in_mount-coord")
    graph.remove((coord, URI_GEOM_PRED_OF_POSE, None))
    [kgraph] = kinematic_graphs(graph)
    with pytest.raises(ConstraintViolation, match="exactly one selected coordinate"):
        kgraph.pose_between(knob, mount)
    assert kgraph.pose_between(door, mount) is None


def test_joint_pose_composes_from_the_child_to_the_parent_root(tmp_path):
    """The three poses differ in rotation or translation, so no two of them commute."""
    across = STATED.replace("(90, 0, 30)", "(0, 90, 0)")
    on_child = STATED.replace("(0.1, 0, 0.2)", "(0, 0.3, 0)")
    scenex = (
        RIG.replace(f"pose flash_in_lens {{ wrt: <camera.lens> {STATED} }}", "")
        .replace(
            "frame tag { }",
            f"frame tag {{ pose tag_in_lens {{ wrt: <camera.lens> {across} }} "
            f"pose tag_in_flash {{ wrt: <flash.flash_origin> {on_child} }} }}",
        )
        .replace("child: <flash.flash_origin>", "child: <flash.tag>")
    )
    graph = _graph(tmp_path, scenex=scenex)
    [tree] = kinematic_trees(graph)
    flash, camera = URIRef(f"{NS}rig/flash/flash_origin"), URIRef(f"{NS}rig/camera/camera_origin")

    pose = tree.joint_pose(URIRef(f"{NS}rig/flash_on_camera"), graph)
    expected = get_transform_between_frames(flash, camera, graph, reverse=True)
    assert np.allclose(pose.as_matrix(), expected.as_matrix())


def test_kdl_rejects_inverted_unsampled_pose(tmp_path):
    scenex = SCENEX.format(kind="mjcf").replace(
        "frame link1_origin { }",
        "frame link1_origin { } frame grip { } "
        f"frame probe {{ pose in_origin {{ wrt: <link1.link1_origin> {STATED} }} "
        f"pose in_grip {{ wrt: <link1.grip> {STATED} }} }}",
    )
    graph = _graph(tmp_path, scenex=scenex)
    _drop_values(graph, f"{NS}arm/link1/probe/in_grip-position-coord", XYZ)
    scene_inst = SceneInstanceModel(URIRef(f"{NS}sx"), graph)
    with pytest.raises(ConstraintViolation, match="must be traversed forward"):
        build_kdl_trees(graph, kinematic_trees(graph), [scene_inst])


def test_kdl_rejects_unsampled_fixed_joint_transform(tmp_path):
    graph = _graph(tmp_path, scenex=RIG)
    _drop_values(graph, f"{NS}{BRACKET_IN_MOUNT}-position-coord", XYZ)
    with pytest.raises(ConstraintViolation, match="Cannot generate a KDL segment for joint"):
        build_kdl_trees(graph, kinematic_trees(graph), [])
