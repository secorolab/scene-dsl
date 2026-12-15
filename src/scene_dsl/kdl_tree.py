"""Build the plain-data representation used to render Orocos KDL trees."""

from __future__ import annotations

import numpy as np
from rdf_utils.constraints import ConstraintViolation
from rdf_utils.models.geom_coord import get_orientation_coord_vals
from rdf_utils.models.vocab import URI_EXEC_PRED_HAS_KINEMATICS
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
    resolve_pose,
)
from scene_dsl.rdf_parser.scenex import SceneInstanceModel


def _body_name(tree: KinematicTreeModel, body: URIRef) -> str:
    """A KDL name unique across trees: the element under the tree the model says owns it."""
    return f"{split_uri(tree.defining_tree_by_body[body])[1]}/{split_uri(body)[1]}"


def _declared_name(tree: KinematicTreeModel, uri: URIRef) -> str:
    """The same, for a joint or a chain, which a tree declares rather than defines."""
    return f"{split_uri(tree.declaring_tree[uri])[1]}/{split_uri(uri)[1]}"


def _joint_data(
    tree: KinematicTreeModel, parent: URIRef, joint_id: URIRef, graph: Graph
) -> tuple[dict, RigidTransform]:
    """Generate the KDL joint definition and child segment transformation.

    Raise ConstraintViolation if the joint transformation requires sampling.
    """
    joint = tree.joints[joint_id]
    transform = tree.joint_pose(joint_id, graph)
    if isinstance(transform, list):
        coord_ids = ", ".join(f"'{coord.id}'" for coord in transform)
        raise ConstraintViolation(
            "kinematics",
            f"Cannot generate a KDL segment for joint '{joint_id}': "
            f"the joint transformation requires sampling of the following "
            f"pose coordinates: {coord_ids}",
        )
    if not isinstance(joint, RevoluteJointModel):
        return {
            "name": _declared_name(tree, joint.id),
            "iri": str(joint.id),
            "axis": None,
        }, transform

    parent_frame = joint.frame_on(parent)
    parent_body = tree.bodies[parent]
    parent_attachment = parent_body.pose_between(parent_frame, parent_body.root_frame.id, graph)
    axis = np.zeros(3)
    axis["xyz".index(joint.axis_on(parent_frame))] = 1.0
    return (
        {
            "name": _declared_name(tree, joint.id),
            "iri": str(joint.id),
            "origin": parent_attachment.translation,
            "axis": parent_attachment.rotation.apply(axis),
            "rotor_inertia": joint.rotor_inertia,
        },
        transform,
    )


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
        pose = resolve_pose(
            frame,
            model.root_frame.id,
            graph,
            model.poses,
            model.pose_coords,
            model.sampled_coords,
        )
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
        if len(coords) > 1:
            coord_ids = ", ".join(f"'{coord.id}'" for coord in coords)
            raise ConstraintViolation(
                "kinematics",
                f"Cannot generate a KDL segment for frame '{frame}': "
                f"the pose path contains multiple unsampled coordinates: {coord_ids}",
            )
        pose_coord = coords[0]
        # The unplaced frame and the coordinate's of frame must have an identity relative transformation.
        offset = resolve_pose(
            frame,
            pose_coord.relation.of_id,
            graph,
            model.poses - {pose_coord.relation.id},
            model.pose_coords,
            model.sampled_coords,
        )
        if not isinstance(offset, RigidTransform) or not np.allclose(offset.as_matrix(), np.eye(4)):
            raise ConstraintViolation(
                "kinematics",
                f"Cannot generate a KDL segment for frame '{frame}' using coordinate "
                f"'{pose_coord.id}': the unsampled pose must be traversed forward "
                "and preceded only by an identity transformation",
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


def _owning_instance(
    tree: KinematicTreeModel, owners: list[SceneInstanceModel]
) -> SceneInstanceModel | None:
    """Select the scene instance providing the tree's mapped inertia.

    Require all candidate instances to agree on the model resources
    and entities used to obtain unstated body inertia.
    """
    bodies_without_stated_inertia = [
        body
        for body in tree.topological_order[1:]
        if (stated := tree.bodies[body].inertia) is None
        or stated.mass is None
        or stated.tensor is None
    ]
    models_by_owner = set()
    for owner in owners:
        sources = []
        for body in bodies_without_stated_inertia:
            mapped = owner.mapped_model(body, tree)
            if mapped is None:
                sources.append(None)
                continue

            mapping = mapped.mapping
            entity = split_uri(body)[1]
            if mapping.target_id == body:
                entity = mapping.entity or entity
            sources.append((mapping.model_id, entity))

        models_by_owner.add(tuple(sources))
    if len(models_by_owner) > 1:
        raise ConstraintViolation(
            "kinematics",
            f"scene instances {sorted(str(owner.id) for owner in owners)} map tree '{tree.id}' "
            f"to different model resources or entities -- its header holds one inertia per body",
        )
    return owners[0] if owners else None


def build_kdl_trees(
    graph: Graph, trees: list[KinematicTreeModel], instances: list[SceneInstanceModel]
) -> list[dict]:
    """Read scene kinematics into the trees the KDL header is built from."""
    kgraphs = kinematic_graphs(graph, trees)
    instance_by_id = {instance.id: instance for instance in instances}
    owners_by_tree: dict[URIRef, list[SceneInstanceModel]] = {}
    for kgraph in kgraphs:
        instance_id = graph.value(None, URI_EXEC_PRED_HAS_KINEMATICS, kgraph.id, any=False)
        if instance_id in instance_by_id:
            for tree in kgraph.trees:
                owners_by_tree.setdefault(tree.id, []).append(instance_by_id[instance_id])
    result = []
    for tree in trees:
        # a tree on no instance's graph belongs to the instances whose models map it
        owners = owners_by_tree.get(tree.id) or [
            instance
            for instance in instances
            if any(
                element in instance.mappings_by_target
                for element in (*tree.composed_trees, *tree.bodies)
            )
        ]
        instance = _owning_instance(tree, owners)
        segments = []
        for child in tree.topological_order[1:]:
            parent = tree.parent[child]
            joint, transform = _joint_data(tree, parent, tree.parent_joint[child], graph)
            mapped = instance.mapped_model(child, tree) if instance is not None else None
            segments.append(
                {
                    "name": _body_name(tree, child),
                    "iri": str(child),
                    "parent": _body_name(tree, parent),
                    "joint": joint,
                    "transform": transform,
                    "inertia": tree.bodies[child].mass_properties(graph, mapped),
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
                                "iri": str(joint_id),
                                "local_name": split_uri(joint_id)[1],
                                "segment": _body_name(tree, tree.joint_child[joint_id]),
                            }
                            for joint_id in tree.path(chain)
                            if isinstance(tree.joints[joint_id], RevoluteJointModel)
                        ],
                    }
                    for chain in tree.chains
                ],
            }
        )

    for kgraph in kgraphs:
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
