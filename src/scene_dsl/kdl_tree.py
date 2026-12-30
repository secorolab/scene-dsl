"""Build the plain-data representation used to render Orocos KDL trees."""

from __future__ import annotations

import numpy as np
from rdf_utils.constraints import ConstraintViolation
from rdf_utils.models.geom_coord import (
    PositionCoordModel,
    get_or_sample_coord_vectorxyz,
    get_orientation_coord_vals,
    select_coordinate,
    to_metres,
)
from rdf_utils.models.geom_rel import PositionModel
from rdf_utils.naming import get_valid_var_name
from rdflib import Graph, URIRef
from rdflib.namespace import split_uri
from scipy.spatial.transform import RigidTransform

from scene_dsl.rdf_parser.kinematics import (
    KinematicGraphModel,
    KinematicTreeModel,
    RevoluteJointModel,
    RigidBodyModel,
    kinematic_graphs,
    kinematic_trees,
    resolve_pose,
)
from scene_dsl.rdf_parser.scenex import scene_instances


def _body_name(tree: KinematicTreeModel, body: URIRef) -> str:
    """A KDL name unique across trees: the element under the tree the model says owns it."""
    return f"{split_uri(tree.defining_tree_by_body[body])[1]}/{split_uri(body)[1]}"


def _declared_name(tree: KinematicTreeModel, uri: URIRef) -> str:
    """The same, for a joint or a chain, which a tree declares rather than defines."""
    return f"{split_uri(tree.declaring_tree[uri])[1]}/{split_uri(uri)[1]}"


def _joint_data(
    tree: KinematicTreeModel, parent: URIRef, child: URIRef, joint_id: URIRef, graph: Graph
) -> tuple[dict, RigidTransform]:
    """The KDL joint, and the child body's pose on the parent body at zero joint position.

    Raise ConstraintViolation if no pose relates a fixed joint's frames, or the
    transformation requires sampling.
    """
    joint = tree.joints[joint_id]
    parent_frame, child_frame = joint.frame_on(parent), joint.frame_on(child)
    on_parent = tree.bodies[parent].pose_of(parent_frame, graph)
    on_child = tree.bodies[child].pose_of(child_frame, graph)
    if isinstance(joint, RevoluteJointModel):
        across = RigidTransform.identity()
        if joint.offset is not None:
            coord_id = select_coordinate(PositionModel(joint.offset, graph), graph)
            if coord_id is None:
                raise ConstraintViolation(
                    "kinematics", f"the offset of joint '{joint_id}' needs exactly one coordinate"
                )
            coord = PositionCoordModel(coord_id, graph)
            offset = get_or_sample_coord_vectorxyz(coord, graph)
            across = RigidTransform.from_translation(to_metres(offset, coord.unit, coord.id))
    else:
        across = resolve_pose(child_frame, parent_frame, graph)
        if across is None:
            raise ConstraintViolation(
                "kinematics",
                f"no pose places frame '{child_frame}' on frame '{parent_frame}', which fixed "
                f"joint '{joint_id}' holds together",
            )

    unsampled = [
        coord for pose in (on_parent, across, on_child) if isinstance(pose, list) for coord in pose
    ]
    if unsampled:
        coord_ids = ", ".join(f"'{coord.id}'" for coord in unsampled)
        raise ConstraintViolation(
            "kinematics",
            f"Cannot generate a KDL segment for joint '{joint_id}': "
            f"the joint transformation requires sampling of the following "
            f"pose coordinates: {coord_ids}",
        )

    data = {
        "name": _declared_name(tree, joint_id),
        "iri": str(joint_id),
        "axis": None,
    }
    if isinstance(joint, RevoluteJointModel):
        axis = np.zeros(3)
        axis["xyz".index(joint.axis_on(parent_frame))] = 1.0
        data.update(
            origin=on_parent.translation,
            axis=on_parent.rotation.apply(axis),
            rotor_inertia=joint.rotor_inertia,
        )
    return data, on_parent * across * on_child.inv()


def _body_frame_segments(
    body_name: str, model: RigidBodyModel, graph: Graph
) -> tuple[list[dict], dict[URIRef, str], list[dict]]:
    """Generate KDL segments for the frames of a rigid body.

    Return fixed segments, a mapping from frame URIs to segment names,
    and unplaced frames requiring position sampling.
    """
    names: dict[URIRef, str] = {model.root_frame.id: body_name}
    segments = []
    unsampled = {}
    for frame in sorted(model.frames - {model.root_frame.id}, key=str):
        pose = resolve_pose(frame, model.root_frame.id, graph)
        if pose is None:
            continue
        if isinstance(pose, list):
            unsampled[frame] = pose
            continue
        names[frame] = f"{body_name}/{split_uri(frame)[1]}"
        segments.append(
            {
                "name": names[frame],
                "iri": str(frame),
                "parent": body_name,
                "joint": None,
                "transform": pose,
                "inertia": None,
            }
        )
    unplaced = []
    for frame, coords in unsampled.items():
        pose_coord = coords[0]
        # The solver places this frame from the coordinate alone.
        if len(coords) > 1 or pose_coord.relation.of_id != frame:
            coord_ids = ", ".join(f"'{coord.id}'" for coord in coords)
            raise ConstraintViolation(
                "kinematics",
                f"Cannot generate a KDL segment for frame '{frame}': the only unsampled pose "
                f"must be a pose of that frame, found {coord_ids}",
            )
        rotation = get_orientation_coord_vals(pose_coord.orientation_coord, graph)
        if rotation is None:
            raise ConstraintViolation(
                "kinematics",
                f"Cannot generate a KDL segment for frame '{frame}': "
                f"coordinate '{pose_coord.id}' requires orientation sampling",
            )
        wrt = pose_coord.relation.wrt_id
        if wrt not in names:
            raise ConstraintViolation(
                "kinematics",
                f"Cannot generate a KDL segment for frame '{frame}': "
                f"reference frame '{wrt}' has no KDL segment on body '{model.id}'",
            )
        names[frame] = f"{body_name}/{split_uri(frame)[1]}"
        unplaced.append(
            {
                "name": names[frame],
                "iri": str(frame),
                "parent": names[wrt],
                "body": body_name,
                "rotation": rotation,
                "position_coord": pose_coord.position_coord.id,
            }
        )
    return segments, names, unplaced


def _frame_segments(
    tree: KinematicTreeModel, graph: Graph
) -> tuple[list[dict], dict[URIRef, str], list[dict]]:
    """The frame leaves of every body of this tree, and the frame a chain end names."""
    names: dict[URIRef, str] = {}
    segments = []
    unplaced = []
    for body, model in sorted(tree.bodies.items(), key=lambda item: str(item[0])):
        body_segments, body_names, body_unplaced = _body_frame_segments(
            _body_name(tree, body), model, graph
        )
        segments.extend(body_segments)
        names.update(body_names)
        unplaced.extend(body_unplaced)
    for chain in tree.chains:
        for frame in (chain.root_frame, chain.tip_frame):
            if frame not in names:
                raise ConstraintViolation(
                    "kinematics",
                    f"chain '{chain.id}' runs to frame '{frame}', which no pose places on a "
                    f"body of tree '{tree.id}'",
                )
    return segments, names, unplaced


def _chain_segment_order(segments: list[dict], root: str, tip: str) -> list[str]:
    """The segments `getChain(root, tip)` yields, in its order.

    Not the tree's joint path: `_frame_segments` adds leaves the graph has no joint for.
    """
    parent_of = {segment["name"]: segment["parent"] for segment in segments}
    walked: list[str] = []
    current = tip
    while current != root:
        walked.append(current)
        current = parent_of.get(current)
        if current is None:
            raise ConstraintViolation(
                "kinematics", f"chain tip '{tip}' does not descend from its root '{root}'"
            )
    walked.reverse()
    return walked


def _chain_frames(
    tree: KinematicTreeModel, root: str, order: list[str], segments: list[dict], names: dict
) -> tuple[dict[str, dict], dict[str, int]]:
    """Where the chain's own numbering puts each frame and body it reaches.

    A frame the chain runs through is a segment of it, so it is at that index and nowhere
    else. Any other frame hangs off a segment the chain does have, so it is that segment's
    index and the leaf's own transform -- which is what spares a consumer a second solver
    for a pose the chain already computed. The chain counts its root as 0, so slice segment
    i is i + 1.
    """
    index_by_segment = {name: index for index, name in enumerate([root, *order])}
    parent_of = {segment["name"]: segment["parent"] for segment in segments}
    transform_of = {segment["name"]: segment["transform"] for segment in segments}

    frames: dict[str, dict] = {}
    for frame, name in names.items():
        if name in index_by_segment:
            frames[str(frame)] = {"index": index_by_segment[name], "offset": None}
        elif parent_of.get(name) in index_by_segment:
            frames[str(frame)] = {
                "index": index_by_segment[parent_of[name]],
                "offset": transform_of[name],
            }

    bodies = {
        str(body): index_by_segment[_body_name(tree, body)]
        for body in tree.bodies
        if _body_name(tree, body) in index_by_segment
    }
    return frames, bodies


def _reachable(tree, chain, segments: list[dict], frame_names: dict) -> dict:
    """The chain's `frames` and `bodies` lookups, keyed by IRI."""
    root = frame_names[chain.root_frame]
    order = _chain_segment_order(segments, root, frame_names[chain.tip_frame])
    frames, bodies = _chain_frames(tree, root, order, segments, frame_names)
    return {
        "frames": frames,
        "bodies": bodies,
        # What the chain ends at, for a consumer that means "the tip" without naming a frame.
        "tip_index": len(order),
    }


def _placed_body_tree(kgraph: KinematicGraphModel, body: RigidBodyModel, graph: Graph) -> dict:
    """The one-body tree a body no joint articulates stands as in the world model.

    KDL reaches a segment only through the tree that holds it, so a body the scene merely
    places needs one of its own to be posed and read back at all. It is named after the body,
    since every placed body of a graph would otherwise carry the graph's name.
    """
    local = split_uri(body.id)[1]
    root = f"{split_uri(kgraph.id)[1]}/{local}"
    segments, _, unplaced = _body_frame_segments(root, body, graph)
    return {
        "name": local,
        "cpp_name": get_valid_var_name(local),
        "iri": str(body.id),
        "root": root,
        "root_iri": str(body.id),
        "segments": segments,
        "unplaced_frames": unplaced,
        "chains": [],
    }


def build_kdl_trees(graph: Graph) -> list[dict]:
    """Read scene kinematics into the trees the KDL header is built from."""
    trees, instances = kinematic_trees(graph), scene_instances(graph)
    result = []
    for tree in trees:
        segments = []
        for child in tree.topological_order[1:]:
            parent = tree.parent[child]
            joint, transform = _joint_data(tree, parent, child, tree.parent_joint[child], graph)
            models = {
                mapped.mapping.body_resource(child): mapped
                for instance in instances
                if (mapped := instance.mapped_model(child, tree)) is not None
            }
            if len(models) > 1:
                raise ConstraintViolation(
                    "kinematics",
                    f"scene instances map body '{child}' to different models, "
                    "which KDL generation does not support",
                )
            segments.append(
                {
                    "name": _body_name(tree, child),
                    "iri": str(child),
                    "parent": _body_name(tree, parent),
                    "joint": joint,
                    "transform": transform,
                    "inertia": tree.bodies[child].mass_properties(
                        graph, next(iter(models.values()), None)
                    ),
                }
            )

        frame_segments, frame_names, unplaced = _frame_segments(tree, graph)
        segments.extend(frame_segments)
        result.append(
            {
                "name": split_uri(tree.id)[1],
                "cpp_name": get_valid_var_name(split_uri(tree.id)[1]),
                "iri": str(tree.id),
                "root": _body_name(tree, tree.root),
                "root_iri": str(tree.root),
                "segments": segments,
                "unplaced_frames": unplaced,
                "chains": [
                    {
                        "name": _declared_name(tree, chain.id),
                        "cpp_name": get_valid_var_name(_declared_name(tree, chain.id)),
                        "iri": str(chain.id),
                        "root": frame_names[chain.root_frame],
                        "tip": frame_names[chain.tip_frame],
                        **_reachable(tree, chain, segments, frame_names),
                        "joints": [
                            {
                                "name": _declared_name(tree, joint_id),
                                "local_name": split_uri(joint_id)[1],
                            }
                            for joint_id in tree.path(chain)
                            if isinstance(tree.joints[joint_id], RevoluteJointModel)
                        ],
                    }
                    for chain in tree.chains
                ],
            }
        )

    for kgraph in kinematic_graphs(graph, trees):
        for body in kgraph.free_bodies.values():
            result.append(_placed_body_tree(kgraph, body, graph))
    _ensure_names_are_distinct(result)
    return result


def _ensure_names_are_distinct(trees: list[dict]) -> None:
    """Every name the header holds stands for one element.

    KDL knows a segment or a joint by its name, and the header's IRI table is keyed by
    those names, so two elements sharing one would leave a scene with a name that means
    two things and a table that holds whichever came first.
    """
    named: dict[str, str] = {}
    for tree in trees:
        elements = [(tree["cpp_name"], tree["iri"]), (tree["root"], tree["root_iri"])]
        for segment in tree["segments"]:
            elements.append((segment["name"], segment["iri"]))
            if segment["joint"] is not None:
                elements.append((segment["joint"]["name"], segment["joint"]["iri"]))
        elements.extend((chain["cpp_name"], chain["iri"]) for chain in tree["chains"])

        for name, iri in elements:
            if named.setdefault(name, iri) != iri:
                raise ConstraintViolation(
                    "kinematics",
                    f"'{name}' names both '{named[name]}' and '{iri}': two elements the "
                    f"header must tell apart are called the same thing",
                )
