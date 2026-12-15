# SPDX-License-Identifier: MPL-2.0
"""The kinematics a scene's graph states: bodies, joints, chains, trees, and the graph itself.

Two things the graph leaves for the reader. A joint's attachments are a set, so which of
its bodies carries the other is only settled by walking out of a declared root. And a tree
composing another states no edge to it, so a component is expanded by activating every
tree whose root body the walk reaches.

Trees are views over the kinematics a graph states, and nothing in the metamodel stops two
of them sharing bodies. This reads them as though nothing does: a body has one describing
tree, an element one name, a tree one tree holding it. Views that overlap without one
holding the other are reported rather than read, since the answer would be arbitrary.
"""

from __future__ import annotations

import math
from collections import deque
from collections.abc import Collection, Iterator
from dataclasses import dataclass, field
from itertools import pairwise

import numpy as np
from rdf_utils.constraints import ConstraintViolation
from rdf_utils.models.common import ModelBase
from rdf_utils.models.geom_coord import (
    PoseCoordModel,
    compose_pose_coords,
    get_pose_coords,
    get_translation_between_points,
    is_sampled,
)
from rdf_utils.models.geom_rel import (
    FrameModel,
    PoseModel,
    find_relation_path,
    relation_neighbors,
)
from rdf_utils.models.vocab import (
    URI_ACT_PRED_JOINT,
    URI_ACT_PRED_ROTOR_INERTIA,
    URI_DYN_PRED_ABOUT,
    URI_DYN_PRED_IXX,
    URI_DYN_PRED_IXY,
    URI_DYN_PRED_IXZ,
    URI_DYN_PRED_IYY,
    URI_DYN_PRED_IYZ,
    URI_DYN_PRED_IZZ,
    URI_DYN_PRED_MASS,
    URI_DYN_PRED_OF_BODY,
    URI_DYN_PRED_OF_INERTIA,
    URI_DYN_TYPE_RIGID_BODY_INERTIA,
    URI_GEOM_PRED_LINES,
    URI_GEOM_PRED_ORIGIN,
    URI_GEOM_PRED_SIMPLICES,
    URI_GEOM_PRED_VECT_X,
    URI_GEOM_PRED_VECT_Y,
    URI_GEOM_PRED_VECT_Z,
    URI_GEOM_TYPE_FRAME,
    URI_GEOM_TYPE_KGRAPH,
    URI_GEOM_TYPE_KTREE,
    URI_GEOM_TYPE_POSE,
    URI_GEOM_TYPE_RIGID_BODY,
    URI_KC_EXT_PRED_ANCHOR,
    URI_KC_EXT_PRED_OF_JOINT,
    URI_KC_EXT_PRED_ROOT,
    URI_KC_EXT_PRED_TIP,
    URI_KC_EXT_TYPE_FIXED_JOINT,
    URI_KC_PRED_BETWEEN_ATTACHMENTS,
    URI_KC_PRED_COMMON_AXIS,
    URI_KC_PRED_JOINTS,
    URI_KC_PRED_ORIGIN_OFFSET,
    URI_KC_STAT_JNT_POSITION,
    URI_KC_TYPE_JOINT,
    URI_KC_TYPE_REVOLUTE_JOINT,
    URI_KC_TYPE_SERIAL,
    URI_QUDT_PRED_UNIT,
    URI_QUDT_PRED_VALUE,
    URI_QUDT_UNIT_G,
    URI_QUDT_UNIT_KG,
    URI_QUDT_UNIT_KG_M2,
    URI_SHAPES_PRED_ATTACHED_TO_FRAME,
)
from rdflib import RDF, Graph, Literal, URIRef
from rdflib.namespace import split_uri
from scipy.spatial.transform import RigidTransform

from scene_dsl.rdf_parser.common import ensure_one_obj_literal, ensure_one_obj_uri
from scene_dsl.rdf_parser.mapped_inertia import read_body_inertia
from scene_dsl.rdf_parser.mappings import MappedModel
from scene_dsl.rdf_parser.shapes import ShapeModel

MASS_IN_KG = {URI_QUDT_UNIT_KG: 1.0, URI_QUDT_UNIT_G: 1e-3}
AXIS_PREDS = {"x": URI_GEOM_PRED_VECT_X, "y": URI_GEOM_PRED_VECT_Y, "z": URI_GEOM_PRED_VECT_Z}
TENSOR_PREDS = (
    (URI_DYN_PRED_IXX, URI_DYN_PRED_IXY, URI_DYN_PRED_IXZ),
    (URI_DYN_PRED_IXY, URI_DYN_PRED_IYY, URI_DYN_PRED_IYZ),
    (URI_DYN_PRED_IXZ, URI_DYN_PRED_IYZ, URI_DYN_PRED_IZZ),
)


def uris(nodes) -> set[URIRef]:
    """The URI nodes of a query, which is all a well-formed graph holds here."""
    return {node for node in nodes if isinstance(node, URIRef)}


def typed(nodes, node_type: URIRef, graph: Graph) -> set[URIRef]:
    """The nodes of a query that carry a type.

    Asked of each candidate, which the store answers from its index -- listing every node
    of the type and intersecting would walk the whole graph to filter two or three nodes.
    """
    return {node for node in uris(nodes) if (node, RDF.type, node_type) in graph}


def _ensure_one_tree(trees: set[URIRef], claim: str) -> URIRef:
    """The tree a narrowing left, once it left one. Which of several it is, if it left
    several, is the model's to say and not a reader's."""
    if len(trees) != 1:
        raise ConstraintViolation("kinematics", f"{claim}: {sorted(trees, key=str)}")
    return next(iter(trees))


def body_of_frame(frame: URIRef, graph: Graph) -> URIRef:
    """The body a frame is a simplex of. A frame sits on one body, or on none."""
    bodies = typed(graph.subjects(URI_GEOM_PRED_SIMPLICES, frame), URI_GEOM_TYPE_RIGID_BODY, graph)
    if len(bodies) != 1:
        raise ConstraintViolation(
            "kinematics", f"frame '{frame}' must be a simplex of one rigid body, found {bodies}"
        )
    return bodies.pop()


def root_frame_of(node: URIRef, graph: Graph) -> FrameModel:
    """The frame a body or a tree is rooted at."""
    frame = ensure_one_obj_uri(graph=graph, subject=node, predicate=URI_KC_EXT_PRED_ROOT)
    if frame is None:
        raise ConstraintViolation("kinematics", f"'{node}' declares no root frame")
    return FrameModel(frame_id=frame, graph=graph)


def poses_between(frames: Collection[URIRef], graph: Graph) -> set[URIRef]:
    """Return pose relations whose endpoints belong to the given set of frames."""
    return {
        pose
        for frame in frames
        for wrt, pose in relation_neighbors(frame, URI_GEOM_TYPE_POSE, graph, reverse=False)
        if wrt in frames
    }


def index_pose_coords(
    poses: set[URIRef], graph: Graph
) -> tuple[dict[URIRef, PoseCoordModel], dict[URIRef, bool]]:
    """Index selected pose coordinates and their sampling status.

    Poses without exactly one valid selected coordinate are omitted.
    Their coordinates are validated when the poses occur in a queried path.

    After sampling or resetting coordinate values, the caller must
    invalidate the corresponding entry using sampled_coords.pop(coord.id, None).
    """
    pose_coords = {}
    sampled_coords = {}
    for pose in poses:
        try:
            [(_, [coord])] = get_pose_coords(graph, [PoseModel(pose, graph)])
            sampled_coords[coord.id] = is_sampled(coord, graph)
        except (ConstraintViolation, TypeError, ValueError):
            continue
        pose_coords[pose] = coord
    return pose_coords, sampled_coords


def resolve_pose(
    of_frame: URIRef,
    wrt_frame: URIRef,
    graph: Graph,
    relations: set[URIRef],
    pose_coords: dict[URIRef, PoseCoordModel],
    sampled_coords: dict[URIRef, bool],
) -> RigidTransform | list[PoseCoordModel] | None:
    """Resolve the pose between two frames using the permitted pose relations.

    Reuse indexed coordinate models and sampling statuses. Read coordinate
    models and sampling statuses from the graph only if they are not indexed.

    Returns:
        The composed rigid transformation, a list of unsampled pose
        coordinates in path order, or None if no pose path exists.

    Raises:
        ConstraintViolation: if a pose on the path does not have exactly
            one selected coordinate.
    """
    path = find_relation_path(
        of_frame, wrt_frame, URI_GEOM_TYPE_POSE, graph, reverse=True, relations=relations
    )
    if path is None:
        return None
    missing = [PoseModel(pose, graph) for pose in path if pose not in pose_coords]
    for pose, selected in get_pose_coords(graph, missing):
        if len(selected) != 1:
            raise ConstraintViolation(
                "geometry",
                f"Pose '{pose.id}' requires exactly one selected coordinate, found {len(selected)}",
            )
        pose_coords[pose.id] = selected[0]
    coords = [pose_coords[pose] for pose in path]
    for coord in coords:
        if coord.id not in sampled_coords:
            sampled_coords[coord.id] = is_sampled(coord, graph)
    unsampled = [coord for coord in coords if not sampled_coords[coord.id]]
    return unsampled or compose_pose_coords(of_frame, coords, graph)


@dataclass
class MassProperties:
    """What a body weighs, in the body's own frame.

    Not a model: a body whose mass its scene leaves to a URDF or an MJCF has no node in
    the graph to read this off.
    """

    mass: float
    com: np.ndarray  # centre of mass, in the body frame
    tensor: np.ndarray  # inertia tensor about the centre of mass, along the body's axes


class InertiaModel(ModelBase):
    """The inertia a scene states for a body: the frame it is taken in, and its values.

    A scene may name the frame and stop there, claiming where a body's mass sits without
    saying how much of it there is; `mass` and `tensor` are then None.
    """

    inertial_frame: FrameModel
    mass: float | None
    tensor: np.ndarray | None

    def __init__(self, inertia_id: URIRef, graph: Graph) -> None:
        super().__init__(node_id=inertia_id, graph=graph)
        if URI_DYN_TYPE_RIGID_BODY_INERTIA not in self.types:
            raise TypeError(f"{self} is not a RigidBodyInertia")

        about = ensure_one_obj_uri(graph=graph, subject=self.id, predicate=URI_DYN_PRED_ABOUT)
        if about is None:
            raise ConstraintViolation("dynamics", f"{self} is about no point")
        frames = typed(graph.subjects(URI_GEOM_PRED_ORIGIN, about), URI_GEOM_TYPE_FRAME, graph)
        if len(frames) != 1:
            raise ConstraintViolation(
                "dynamics", f"{self} is about '{about}', which is the origin of {frames}"
            )
        self.inertial_frame = FrameModel(frame_id=frames.pop(), graph=graph)

        self.mass = None
        self.tensor = None
        coords = uris(graph.subjects(URI_DYN_PRED_OF_INERTIA, self.id))
        if len(coords) > 1:
            raise ConstraintViolation("dynamics", f"{self} has {len(coords)} coordinates")
        if coords:
            self._load_coord(coords.pop(), graph)

    def _load_coord(self, coord: URIRef, graph: Graph) -> None:
        mass = graph.value(coord, URI_DYN_PRED_MASS)
        values = [[graph.value(coord, pred) for pred in row] for row in TENSOR_PREDS]
        stated = [value for row in values for value in row if isinstance(value, Literal)]
        # Values are written together or not at all: a partial one is a body half described.
        if not isinstance(mass, Literal) or not stated:
            return
        if len(stated) != 9:
            raise ConstraintViolation(
                "dynamics", f"inertia coordinate '{coord}' states {len(stated)} of 9 tensor terms"
            )

        units = uris(graph.objects(coord, URI_QUDT_PRED_UNIT)) & MASS_IN_KG.keys()
        if len(units) != 1:
            raise ConstraintViolation(
                "dynamics", f"inertia coordinate '{coord}' must state one mass unit, has {units}"
            )
        self.mass = float(mass.toPython()) * MASS_IN_KG[units.pop()]
        # `stated` holds the nine terms in the order the rows name them.
        self.tensor = np.array([float(term.toPython()) for term in stated], dtype=float).reshape(
            3, 3
        )


class RigidBodyModel(ModelBase):
    """A rigid body with its frames, root frame, attached shapes and inertia."""

    frames: set[URIRef]
    root_frame: FrameModel
    poses: set[URIRef]
    pose_coords: dict[URIRef, PoseCoordModel]
    sampled_coords: dict[URIRef, bool]
    shapes: list[ShapeModel]
    inertia: InertiaModel | None

    def __init__(
        self,
        body_id: URIRef,
        graph: Graph,
        pose_coords: dict[URIRef, PoseCoordModel] | None = None,
        sampled_coords: dict[URIRef, bool] | None = None,
    ) -> None:
        super().__init__(node_id=body_id, graph=graph)
        if URI_GEOM_TYPE_RIGID_BODY not in self.types:
            raise TypeError(f"{self} is not a RigidBody")

        self.frames = uris(graph.objects(self.id, URI_GEOM_PRED_SIMPLICES))
        self.root_frame = root_frame_of(self.id, graph)
        if self.root_frame.id not in self.frames:
            raise ConstraintViolation(
                "kinematics", f"{self} is rooted at '{self.root_frame.id}', which is not its frame"
            )
        self.poses = poses_between(self.frames, graph)
        if pose_coords is None or sampled_coords is None:
            pose_coords, sampled_coords = index_pose_coords(self.poses, graph)
        self.pose_coords = pose_coords
        self.sampled_coords = sampled_coords

        self.shapes = []
        for frame in self.frames:
            for shape in graph.subjects(URI_SHAPES_PRED_ATTACHED_TO_FRAME, frame):
                if not isinstance(shape, URIRef):
                    raise ConstraintViolation("shapes", f"shape '{shape}' on {self} needs an IRI")
                self.shapes.append(ShapeModel(shape, graph))

        inertia = uris(graph.subjects(URI_DYN_PRED_OF_BODY, self.id))
        if len(inertia) > 1:
            raise ConstraintViolation("dynamics", f"{self} has {len(inertia)} inertias")
        self.inertia = InertiaModel(inertia.pop(), graph) if inertia else None

    def resolve_pose_of(
        self, frame: URIRef, wrt_frame: URIRef, graph: Graph
    ) -> RigidTransform | list[PoseCoordModel]:
        """Resolve the pose of a body frame relative to another frame of the same body.

        Return the rigid transformation or the unsampled pose coordinates
        in path order. Only intra-body pose relations are considered.

        Raise ConstraintViolation if no pose path exists.
        """
        pose = resolve_pose(
            frame, wrt_frame, graph, self.poses, self.pose_coords, self.sampled_coords
        )
        if pose is None:
            raise ConstraintViolation(
                "kinematics",
                f"no pose places frame '{frame}' on body '{self.id}' relative to frame "
                f"'{wrt_frame}': a frame other than the body's root needs a pose leading to it",
            )
        return pose

    def pose_of(self, frame: URIRef, graph: Graph) -> RigidTransform:
        """Return the rigid transformation of a frame relative to the body's root frame.

        Raise ConstraintViolation if no intra-body pose path exists or
        the path contains unsampled coordinates.
        """
        pose = self.resolve_pose_of(frame, self.root_frame.id, graph)
        if isinstance(pose, list):
            coord_ids = ", ".join(f"'{coord.id}'" for coord in pose)
            raise ConstraintViolation(
                "kinematics",
                f"The pose of frame '{frame}' relative to body '{self.id}' "
                f"requires sampling of the following pose coordinates: {coord_ids}",
            )
        return pose

    def mass_properties(self, graph: Graph, mapped: MappedModel | None) -> MassProperties:
        """What the body weighs, in its own frame.

        The scene answers, or the URDF or MJCF its model maps the body into does. A body
        is matter, so neither answering is an error -- a frame is what carries no mass.
        """
        stated = self.inertia
        if stated is not None and stated.mass is not None and stated.tensor is not None:
            # The inertia is stated about its frame; a solver wants it about the body's.
            in_body = self.pose_of(stated.inertial_frame.id, graph)
            rotation = in_body.rotation.as_matrix()
            return MassProperties(
                mass=stated.mass,
                # The frame is where the mass is, so its origin is the centre of mass.
                com=in_body.translation,
                # I_body = R I_frame R^T; no parallel-axis term, both frames sit at the CoM
                tensor=rotation @ stated.tensor @ rotation.T,
            )

        if mapped is None:
            raise ConstraintViolation(
                "dynamics",
                f"nothing states the inertia of body '{self.id}': give it mass and "
                f"inertia-matrix in the scene, or map it to a model file that states them",
            )
        # a tree mapping names the tree, so its bodies keep their own names
        entity = split_uri(self.id)[1]
        if mapped.mapping.target_id == self.id:
            entity = mapped.mapping.entity or entity
        mass, com, tensor = read_body_inertia((mapped.mapping.model_id, entity), graph)
        return MassProperties(mass=mass, com=com, tensor=tensor)


class JointModel(ModelBase):
    """A joint and the two frames it holds together.

    The graph states the pair unordered, since which side carries the other is the tree's
    to say, not the joint's -- see `KinematicTreeModel`.
    """

    frames: tuple[URIRef, ...]
    bodies: tuple[URIRef, ...]
    poses: set[URIRef]

    def __init__(self, joint_id: URIRef, graph: Graph) -> None:
        super().__init__(node_id=joint_id, graph=graph)
        if URI_KC_TYPE_JOINT not in self.types:
            raise TypeError(f"{self} is not a Joint")

        self.frames = tuple(sorted(uris(graph.objects(self.id, URI_KC_PRED_BETWEEN_ATTACHMENTS))))
        if len(self.frames) != 2:
            raise ConstraintViolation(
                "kinematics", f"{self} holds {len(self.frames)} attachments, and a joint holds two"
            )
        self.bodies = tuple(body_of_frame(frame, graph) for frame in self.frames)
        self.poses = poses_between(self.frames, graph)

    def other_body(self, body: URIRef) -> URIRef:
        """The body across the joint from this one."""
        if body not in self.bodies:
            raise ValueError(f"joint '{self.id}' does not attach body '{body}'")
        return self.bodies[1] if self.bodies[0] == body else self.bodies[0]

    def frame_on(self, body: URIRef) -> URIRef:
        """The attachment this joint holds on the given body."""
        if body not in self.bodies:
            raise ValueError(f"joint '{self.id}' does not attach body '{body}'")
        return self.frames[self.bodies.index(body)]


class RevoluteJointModel(JointModel):
    """A joint turning about an axis its two attachments share.

    The graph states the axis as a collinearity of two bound vectors, one per attachment;
    `axis_on` names which of a frame's own axes that is. An offset, if stated, displaces
    the child attachment from the parent one.
    """

    axes: dict[URIRef, str]
    offset: URIRef | None
    rotor_inertia: float
    continuous: bool

    def __init__(self, joint_id: URIRef, graph: Graph) -> None:
        super().__init__(joint_id=joint_id, graph=graph)

        common = ensure_one_obj_uri(graph=graph, subject=self.id, predicate=URI_KC_PRED_COMMON_AXIS)
        if common is None:
            raise ConstraintViolation("kinematics", f"{self} turns about no common axis")
        self.axes = dict(
            _axis_of_vector(vector, graph)
            for vector in uris(graph.objects(common, URI_GEOM_PRED_LINES))
        )
        if set(self.axes) != set(self.frames):
            raise ConstraintViolation(
                "kinematics",
                f"the common axis of {self} relates the axes of {sorted(self.axes)}, and not "
                f"those of the frames it attaches",
            )
        if len(set(self.axes.values())) != 1:
            raise ConstraintViolation(
                "kinematics",
                f"{self} makes unlike axes collinear ({', '.join(sorted(self.axes.values()))}): "
                f"which way the child then faces about them is left undetermined",
            )
        self.offset = ensure_one_obj_uri(
            graph=graph, subject=self.id, predicate=URI_KC_PRED_ORIGIN_OFFSET
        )
        self.continuous = not any(
            (limit, RDF.type, URI_KC_STAT_JNT_POSITION) in graph
            for limit in graph.subjects(URI_KC_EXT_PRED_OF_JOINT, self.id)
        )
        actuation = graph.value(predicate=URI_ACT_PRED_JOINT, object=self.id)
        inertia = graph.value(actuation, URI_ACT_PRED_ROTOR_INERTIA) if actuation else None
        self.rotor_inertia = 0.0
        if inertia is not None:
            if graph.value(inertia, URI_QUDT_PRED_UNIT) != URI_QUDT_UNIT_KG_M2:
                raise ConstraintViolation(
                    "dynamics", f"rotor inertia '{inertia}' of {self} must be stated in kg*m^2"
                )
            stated = ensure_one_obj_literal(
                graph=graph, subject=inertia, predicate=URI_QUDT_PRED_VALUE
            )
            value = float(stated.toPython()) if stated is not None else math.nan
            if not math.isfinite(value) or value < 0:
                raise ConstraintViolation(
                    "dynamics",
                    f"rotor inertia '{inertia}' of {self} must state one finite value >= 0, "
                    f"got {stated}",
                )
            self.rotor_inertia = value

    def axis_on(self, frame: URIRef) -> str:
        """Which of the frame's own axes the joint turns about."""
        if frame not in self.axes:
            raise ValueError(f"joint '{self.id}' does not turn about an axis of '{frame}'")
        return self.axes[frame]


def _axis_of_vector(vector: URIRef, graph: Graph) -> tuple[URIRef, str]:
    """The frame a bound axis vector belongs to, and which of its axes it is."""
    for axis, predicate in AXIS_PREDS.items():
        frames = uris(graph.subjects(predicate, vector))
        if frames:
            return frames.pop(), axis
    raise ConstraintViolation("kinematics", f"'{vector}' is no frame's axis")


def joint_model(joint_id: URIRef, graph: Graph) -> JointModel:
    """Create a fixed or revolute joint model according to its RDF type.

    Raise ConstraintViolation if neither supported joint type is specified.
    """
    if (joint_id, RDF.type, URI_KC_TYPE_REVOLUTE_JOINT) in graph:
        return RevoluteJointModel(joint_id=joint_id, graph=graph)
    if (joint_id, RDF.type, URI_KC_EXT_TYPE_FIXED_JOINT) in graph:
        return JointModel(joint_id=joint_id, graph=graph)
    raise ConstraintViolation(
        "kinematics", f"Joint '{joint_id}' must be typed as FixedJoint or RevoluteJoint"
    )


class KinematicChainModel(ModelBase):
    """A serial composition: the frames it runs between, and the joints it runs through.

    The graph states the joints as a set. In what order they run is the component's to
    say, not the chain's, so the ordered path lives there -- see `KinematicTreeModel.path`.
    """

    root_frame: URIRef
    tip_frame: URIRef
    root_body: URIRef
    tip_body: URIRef
    joints: set[URIRef]

    def __init__(self, chain_id: URIRef, graph: Graph) -> None:
        super().__init__(node_id=chain_id, graph=graph)
        if URI_KC_TYPE_SERIAL not in self.types:
            raise TypeError(f"{self} is not a SerialComposition")

        root = ensure_one_obj_uri(graph=graph, subject=self.id, predicate=URI_KC_EXT_PRED_ROOT)
        tip = ensure_one_obj_uri(graph=graph, subject=self.id, predicate=URI_KC_EXT_PRED_TIP)
        if root is None or tip is None:
            raise ConstraintViolation("kinematics", f"{self} declares no root or no tip")
        self.root_frame = root
        self.tip_frame = tip
        self.root_body = body_of_frame(root, graph)
        self.tip_body = body_of_frame(tip, graph)
        self.joints = uris(graph.objects(self.id, URI_KC_PRED_JOINTS))


class _KinematicIndex:
    """Graph-level index used to reconstruct directed, composed kinematics."""

    def __init__(self, graph: Graph) -> None:
        self.joints = {
            joint_id: joint_model(joint_id, graph)
            for joint_id in sorted(uris(graph.subjects(RDF.type, URI_KC_TYPE_JOINT)), key=str)
        }
        self.chains = [
            KinematicChainModel(chain_id, graph)
            for chain_id in sorted(uris(graph.subjects(RDF.type, URI_KC_TYPE_SERIAL)), key=str)
        ]

        self.joint_poses = {
            pose: not isinstance(joint, RevoluteJointModel)
            for joint in self.joints.values()
            for pose in joint.poses
        }
        self.pose_coords, self.sampled_coords = index_pose_coords(
            uris(graph.subjects(RDF.type, URI_GEOM_TYPE_POSE)), graph
        )

        self.joints_by_body: dict[URIRef, set[URIRef]] = {}
        for joint in self.joints.values():
            for body in joint.bodies:
                self.joints_by_body.setdefault(body, set()).add(joint.id)

        self.joints_by_tree: dict[URIRef, set[URIRef]] = {}
        self.trees_by_root_body: dict[URIRef, set[URIRef]] = {}
        self.kgraphs = uris(graph.subjects(RDF.type, URI_GEOM_TYPE_KGRAPH))
        tree_ids = uris(graph.subjects(RDF.type, URI_GEOM_TYPE_KTREE)) | self.kgraphs
        for tree_id in sorted(tree_ids, key=str):
            self.joints_by_tree[tree_id] = (
                uris(graph.objects(tree_id, URI_KC_PRED_JOINTS)) & self.joints.keys()
            )
            for root_frame in uris(graph.objects(tree_id, URI_KC_EXT_PRED_ROOT)):
                root_body = body_of_frame(root_frame, graph)
                self.trees_by_root_body.setdefault(root_body, set()).add(tree_id)

    def component_roots(self) -> list[URIRef]:
        """Bodies with no joint declared by a tree rooted elsewhere."""
        roots = []
        for body, rooted_trees in self.trees_by_root_body.items():
            local_joints: set[URIRef] = set()
            for tree_id in rooted_trees:
                local_joints.update(self.joints_by_tree[tree_id])
            if self.joints_by_body.get(body, set()) <= local_joints:
                roots.append(body)
        return sorted(roots, key=str)

    def activate_rooted_trees(self, body: URIRef, active_joints: dict[URIRef, URIRef]) -> None:
        """Activate each tree rooted at a body reached by the walk."""
        for tree_id in sorted(self.trees_by_root_body.get(body, set()), key=str):
            for joint_id in sorted(self.joints_by_tree[tree_id], key=str):
                active_joints.setdefault(joint_id, tree_id)

    def defining_tree(self, body: URIRef, declaring_tree: URIRef | None) -> URIRef:
        """Tree whose model mapping defines a body.

        A tree rooted at the body defines it when one of that tree's own joints touches
        the body. Otherwise the body remains in the tree whose joint reached it.
        """
        rooted_trees = self.trees_by_root_body.get(body)
        if not rooted_trees:
            if declaring_tree is None:
                raise ConstraintViolation(
                    "kinematics", f"body '{body}' is not rooted in or reached by a tree"
                )
            return declaring_tree

        touching = self.joints_by_body.get(body, set())
        candidates = {
            tree_id for tree_id in rooted_trees if self.joints_by_tree[tree_id] & touching
        }
        return _ensure_one_tree(
            candidates or rooted_trees,
            f"body '{body}' is the root of several trees whose joints touch it, so which "
            f"one describes it cannot be told",
        )


@dataclass(eq=False)
class ComposedTree:
    """A tree of a component, the tree it is composed into, and the trees composed into it."""

    id: URIRef
    # each tree links back to the other, so a generated repr or eq would recurse forever
    composed_by: ComposedTree | None = field(default=None, repr=False)
    composes: list[ComposedTree] = field(default_factory=list, repr=False)

    def composing_trees(self) -> Iterator[ComposedTree]:
        """This tree, then each tree it is composed into, innermost first."""
        composing_tree = self
        while composing_tree is not None:
            yield composing_tree
            composing_tree = composing_tree.composed_by


@dataclass
class _ExpandedComponent:
    """One directed component expanded from a top-level root body."""

    root_body: URIRef
    bodies: dict[URIRef, RigidBodyModel]
    parent_by_body: dict[URIRef, URIRef]
    parent_joint_by_body: dict[URIRef, URIRef]
    defining_tree_by_body: dict[URIRef, URIRef]
    declaring_tree_by_joint: dict[URIRef, URIRef]
    body_order: list[URIRef]
    chains: list[KinematicChainModel]
    chain_paths: dict[URIRef, tuple[URIRef, ...]]


def _expand_component(
    root_body: URIRef,
    index: _KinematicIndex,
    graph: Graph,
    claimed_bodies: set[URIRef],
) -> _ExpandedComponent:
    """Direct one component by walking outwards from its root."""
    component = _ExpandedComponent(
        root_body=root_body,
        bodies={
            root_body: RigidBodyModel(root_body, graph, index.pose_coords, index.sampled_coords)
        },
        parent_by_body={},
        parent_joint_by_body={},
        defining_tree_by_body={root_body: index.defining_tree(root_body, declaring_tree=None)},
        declaring_tree_by_joint={},
        body_order=[],
        chains=[],
        chain_paths={},
    )
    active_joints = component.declaring_tree_by_joint  # joint -> declaring tree
    pending = deque([root_body])

    while pending:
        body = pending.popleft()
        component.body_order.append(body)
        index.activate_rooted_trees(body, active_joints)

        available = index.joints_by_body.get(body, set()) & active_joints.keys()
        for joint_id in sorted(available, key=str):
            # The joint this body hangs from, met again from the other side.
            if joint_id == component.parent_joint_by_body.get(body):
                continue

            child = index.joints[joint_id].other_body(body)
            if child in component.bodies:
                raise ConstraintViolation(
                    "kinematics",
                    f"joint '{joint_id}' creates a cycle or a second path to body '{child}': "
                    f"a tree reaches each of its bodies exactly one way",
                )
            if child in claimed_bodies:
                raise ConstraintViolation(
                    "kinematics",
                    f"joint '{joint_id}' connects the component rooted at '{root_body}' to "
                    f"'{child}', which hangs from a root of its own",
                )

            declaring_tree = active_joints[joint_id]
            claimed_bodies.add(child)
            component.bodies[child] = RigidBodyModel(
                child, graph, index.pose_coords, index.sampled_coords
            )
            component.parent_by_body[child] = body
            component.parent_joint_by_body[child] = joint_id
            component.defining_tree_by_body[child] = index.defining_tree(child, declaring_tree)
            pending.append(child)

    return component


def _expand_components(index: _KinematicIndex, graph: Graph) -> list[_ExpandedComponent]:
    """Expand every top-level component exactly once."""
    roots = index.component_roots()
    claimed_bodies = set(roots)  # reserve all roots before any component is walked
    components = [_expand_component(root, index, graph, claimed_bodies) for root in roots]

    # checked across all roots: a joint one root's walk declares may place a body under another root
    active_joints: set[URIRef] = set()
    parent_joints: set[URIRef] = set()
    for component in components:
        active_joints.update(component.declaring_tree_by_joint)
        parent_joints.update(component.parent_joint_by_body.values())

    unreached = active_joints - parent_joints
    if unreached:
        raise ConstraintViolation(
            "kinematics",
            f"nothing reaches {sorted(unreached, key=str)}: those joints are the parent of "
            f"no body the walk out of any root found",
        )

    return components


def _chain_path(chain: KinematicChainModel, component: _ExpandedComponent) -> tuple[URIRef, ...]:
    """Ordered root-to-tip joints recovered from directed parent links."""
    path = []
    body = chain.tip_body
    while body != chain.root_body:
        if body not in component.parent_by_body:
            raise ConstraintViolation("kinematics", f"{chain} has a tip not below its root")
        path.append(component.parent_joint_by_body[body])
        body = component.parent_by_body[body]
    return tuple(reversed(path))


def _assign_chains(index: _KinematicIndex, components: list[_ExpandedComponent]) -> None:
    """Assign each declared chain to the component containing both endpoints."""
    component_by_body = {body: component for component in components for body in component.bodies}

    for chain in index.chains:
        component = component_by_body.get(chain.root_body)
        if component is None or component_by_body.get(chain.tip_body) is not component:
            raise ConstraintViolation(
                "kinematics",
                f"{chain} runs from body '{chain.root_body}' to body '{chain.tip_body}', but "
                f"no joints lead from the one to the other: a chain is a path through a tree",
            )
        if chain.root_frame != component.bodies[chain.root_body].root_frame.id:
            raise ConstraintViolation(
                "kinematics",
                f"{chain} starts at '{chain.root_frame}', which is not the root frame of "
                f"body '{chain.root_body}': a chain carries no offset before its first joint",
            )

        path = _chain_path(chain, component)
        if set(path) != chain.joints:
            raise ConstraintViolation(
                "kinematics",
                f"{chain} declares joints {sorted(chain.joints, key=str)}, but its "
                f"root-to-tip path contains {sorted(path, key=str)}",
            )
        component.chain_paths[chain.id] = path
        component.chains.append(chain)


def _trees_held(tree: URIRef, component: _ExpandedComponent, index: _KinematicIndex) -> set[URIRef]:
    """The trees a tree's joints reach into: a device touches its own bodies, an assembly
    the devices it joins. No edge states it."""
    held = set()
    for joint_id in index.joints_by_tree[tree]:
        for body in index.joints[joint_id].bodies:
            defining_tree = component.defining_tree_by_body.get(body)
            if defining_tree is not None and defining_tree != tree:
                held.add(defining_tree)
    return held


def _top_level_tree(component: _ExpandedComponent, index: _KinematicIndex) -> URIRef | None:
    """Outermost tree naming a component; the graph itself where it articulates bodies of
    its own, and nothing for a body it only places."""
    root = component.root_body
    rooted = index.trees_by_root_body[root]
    candidates = rooted - index.kgraphs
    if not candidates:
        if not component.parent_joint_by_body:
            return None
        return _ensure_one_tree(
            rooted,
            f"body '{root}' is joined to others, and is the root of several graphs, so "
            f"which of them the kinematics under it belongs to cannot be told",
        )
    if len(candidates) == 1:
        return next(iter(candidates))

    composed = {held for tree in candidates for held in _trees_held(tree, component, index)}
    return _ensure_one_tree(
        candidates - composed or candidates,
        f"several trees are rooted at body '{root}' and none of them holds the others, so "
        f"which one names the kinematics under it cannot be told",
    )


def _composed_trees(
    component: _ExpandedComponent, index: _KinematicIndex
) -> dict[URIRef, ComposedTree]:
    """Every tree of the component, linked to the tree it is composed into. Trees sharing a
    root body nest by how much each holds; the outermost hangs from the tree whose joint
    attached that body."""
    composed_by: dict[URIRef, URIRef] = {}
    for body in component.body_order:
        rooted = index.trees_by_root_body.get(body, set()) - index.kgraphs
        holds = {tree: _trees_held(tree, component, index) & rooted for tree in rooted}
        if len({len(held) for held in holds.values()}) != len(rooted):
            counts = ", ".join(
                f"'{tree}' holds {len(held)}" for tree, held in sorted(holds.items())
            )
            raise ConstraintViolation(
                "kinematics",
                f"several trees are rooted at body '{body}' and each holds as many other "
                f"trees as the next, so which of them composes the other cannot be told "
                f"({counts}). An assembly is the tree whose joints reach into the ones it "
                f"holds together",
            )

        # trees at one root must nest: overlapping views have no single describing tree
        order = sorted(rooted, key=lambda tree: len(holds[tree]))
        for inner, outer in pairwise(order):
            if inner not in holds[outer]:
                raise ConstraintViolation(
                    "kinematics",
                    f"trees '{inner}' and '{outer}' are both rooted at body '{body}' and "
                    f"neither is composed into the other, so they overlap: a tree may share "
                    f"the bodies of another only by holding it",
                )
            composed_by[inner] = outer

        joint = component.parent_joint_by_body.get(body)
        if order and joint is not None:
            holder = component.declaring_tree_by_joint[joint]
            if holder != order[-1]:
                composed_by[order[-1]] = holder

    tree_ids = {
        tree for body in component.bodies for tree in index.trees_by_root_body.get(body, ())
    }
    composed_trees = {tree_id: ComposedTree(tree_id) for tree_id in tree_ids}
    for tree_id, composing_tree_id in composed_by.items():
        composed_trees[tree_id].composed_by = composed_trees[composing_tree_id]
        composed_trees[composing_tree_id].composes.append(composed_trees[tree_id])
    return composed_trees


def _declaring_trees(
    component: _ExpandedComponent, composed_trees: dict[URIRef, ComposedTree], default: URIRef
) -> dict[URIRef, URIRef]:
    """What declares each joint and chain: the walk states a joint's tree, and a chain
    belongs to the innermost tree holding both the bodies it runs between."""
    declaring = dict(component.declaring_tree_by_joint)
    for chain in component.chains:
        root_body_tree = composed_trees[component.defining_tree_by_body[chain.root_body]]
        tip_body_tree = composed_trees[component.defining_tree_by_body[chain.tip_body]]
        trees_holding_root = {tree.id for tree in root_body_tree.composing_trees()}
        declaring[chain.id] = next(
            (tree.id for tree in tip_body_tree.composing_trees() if tree.id in trees_holding_root),
            default,
        )
    return declaring


class KinematicTreeModel(ModelBase):
    """One directed kinematic component, including all composed trees."""

    root_frame: FrameModel
    root: URIRef
    bodies: dict[URIRef, RigidBodyModel]
    joints: dict[URIRef, JointModel]
    parent: dict[URIRef, URIRef]
    parent_joint: dict[URIRef, URIRef]
    joint_child: dict[URIRef, URIRef]
    defining_tree_by_body: dict[URIRef, URIRef]
    declaring_tree: dict[URIRef, URIRef]
    topological_order: tuple[URIRef, ...]
    chains: tuple[KinematicChainModel, ...]
    chain_paths: dict[URIRef, tuple[URIRef, ...]]
    composed_trees: dict[URIRef, ComposedTree]
    pose_coords: dict[URIRef, PoseCoordModel]
    joint_poses: dict[URIRef, bool]
    sampled_coords: dict[URIRef, bool]

    def __init__(
        self,
        tree_id: URIRef,
        graph: Graph,
        component: _ExpandedComponent,
        index: _KinematicIndex,
    ) -> None:
        super().__init__(node_id=tree_id, graph=graph)
        if not self.types & {URI_GEOM_TYPE_KTREE, URI_GEOM_TYPE_KGRAPH}:
            raise TypeError(f"{self} is not a KinematicTree")

        self.pose_coords = index.pose_coords
        self.joint_poses = index.joint_poses
        self.sampled_coords = index.sampled_coords

        self.root = component.root_body
        # Off the root body: a graph rooted at several bodies states no one frame.
        self.root_frame = component.bodies[self.root].root_frame
        self.topological_order = tuple(component.body_order)
        self.bodies = dict(component.bodies)
        self.parent = dict(component.parent_by_body)
        self.parent_joint = dict(component.parent_joint_by_body)
        self.joint_child = {joint: body for body, joint in self.parent_joint.items()}
        self.joints = {joint_id: index.joints[joint_id] for joint_id in self.parent_joint.values()}
        self.defining_tree_by_body = dict(component.defining_tree_by_body)
        self.chains = tuple(component.chains)
        self.chain_paths = dict(component.chain_paths)
        self.composed_trees = _composed_trees(component, index)
        self.declaring_tree = _declaring_trees(component, self.composed_trees, default=self.id)

    def path(self, chain: KinematicChainModel) -> tuple[URIRef, ...]:
        """The joints of a chain, root outwards, as the walk out of this root ordered them."""
        return self.chain_paths[chain.id]

    def trees_holding(self, element: URIRef) -> Iterator[ComposedTree]:
        """The trees holding the element, innermost first."""
        tree_of_element = (
            self.defining_tree_by_body.get(element) or self.declaring_tree.get(element) or element
        )
        composed_tree = self.composed_trees.get(tree_of_element)
        return composed_tree.composing_trees() if composed_tree is not None else iter(())

    def holds(self, tree: URIRef, element: URIRef) -> bool:
        """Whether the tree holds the element, directly or through the trees it composes."""
        return element == tree or any(holding.id == tree for holding in self.trees_holding(element))

    def joint_pose(self, joint_id: URIRef, graph: Graph) -> RigidTransform | list[PoseCoordModel]:
        """Resolve the child body's pose relative to the parent body at zero joint position.

        Return the rigid transformation or the unsampled pose coordinates
        in path order from the child body's root frame to the parent body's
        root frame.
        """
        joint = self.joints[joint_id]
        child = self.joint_child[joint_id]
        parent = self.parent[child]
        parent_frame, child_frame = joint.frame_on(parent), joint.frame_on(child)
        across = RigidTransform.identity()
        if not isinstance(joint, RevoluteJointModel):
            # A fixed joint holds its frames at the pose between them, coincident only without one.
            posed = resolve_pose(
                child_frame, parent_frame, graph, joint.poses, self.pose_coords, self.sampled_coords
            )
            if posed is not None:
                across = posed
        elif joint.offset is not None:
            offset = get_translation_between_points(
                FrameModel(child_frame, graph).origin, FrameModel(parent_frame, graph).origin, graph
            )
            if offset is None:
                raise ConstraintViolation(
                    "kinematics", f"joint '{joint.id}' has an offset with no coordinates"
                )
            across = RigidTransform.from_translation(offset)
        parent_body, child_body = self.bodies[parent], self.bodies[child]
        on_parent = parent_body.resolve_pose_of(parent_frame, parent_body.root_frame.id, graph)
        on_child = child_body.resolve_pose_of(child_frame, child_body.root_frame.id, graph)
        unsampled = on_child[::-1] if isinstance(on_child, list) else []
        for pose in (across, on_parent):
            if isinstance(pose, list):
                unsampled.extend(pose)
        return unsampled or on_parent * across * on_child.inv()

    def pose_through_fixed_joints(
        self, of_frame: URIRef, wrt_frame: URIRef, graph: Graph
    ) -> RigidTransform | list[PoseCoordModel] | None:
        """Resolve the pose between two frames connected through fixed joints.

        Find the nearest common ancestor body reachable from both frames
        through fixed joints. Compose transformations directly between joint
        attachment frames without traversing joints above the common ancestor.

        Returns:
            The rigid transformation, a list of unsampled pose coordinates
            in path order, or None if the frames are not connected through
            fixed joints.
        """
        if of_frame == wrt_frame:
            return RigidTransform.identity()
        fixed_ancestors = []
        for frame in (of_frame, wrt_frame):
            body = body_of_frame(frame, graph)
            bodies = [body]
            while body in self.parent_joint and not isinstance(
                self.joints[self.parent_joint[body]], RevoluteJointModel
            ):
                body = self.parent[body]
                bodies.append(body)
            fixed_ancestors.append(bodies)
        of_bodies, wrt_bodies = fixed_ancestors
        common = next((body for body in of_bodies if body in wrt_bodies), None)
        if common is None:
            return None

        poses_on_common = []
        for frame, bodies in ((of_frame, of_bodies), (wrt_frame, wrt_bodies)):
            pose, unsampled = RigidTransform.identity(), []
            for body in bodies[: bodies.index(common)]:
                joint = self.joints[self.parent_joint[body]]
                child_frame, parent_frame = joint.frame_on(body), joint.frame_on(self.parent[body])
                on_body = self.bodies[body].resolve_pose_of(frame, child_frame, graph)
                # Assume coincident attachment frames if no direct pose is specified.
                across = resolve_pose(
                    child_frame,
                    parent_frame,
                    graph,
                    joint.poses,
                    self.pose_coords,
                    self.sampled_coords,
                )
                for step in (on_body, across):
                    if isinstance(step, list):
                        unsampled.extend(step)
                    elif step is not None:
                        pose = step * pose
                frame = parent_frame
            poses_on_common.append((frame, pose, unsampled))
        (of_attachment, of_pose, of_unsampled), (wrt_attachment, wrt_pose, wrt_unsampled) = (
            poses_on_common
        )
        on_common = self.bodies[common].resolve_pose_of(of_attachment, wrt_attachment, graph)
        if isinstance(on_common, list):
            of_unsampled.extend(on_common)
        return of_unsampled + wrt_unsampled[::-1] or wrt_pose.inv() * on_common * of_pose


def kinematic_trees(graph: Graph) -> list[KinematicTreeModel]:
    """Read all top-level kinematic components from the graph. A body the scene only
    places is articulated by nothing, so no tree is built for it."""
    index = _KinematicIndex(graph)
    components = _expand_components(index, graph)
    _assign_chains(index, components)
    trees = ((component, _top_level_tree(component, index)) for component in components)
    return [
        KinematicTreeModel(tree_id, graph, component, index)
        for component, tree_id in trees
        if tree_id is not None
    ]


def root_bodies(node: URIRef, graph: Graph) -> set[URIRef]:
    """The bodies a graph hangs from: what its trees stand on, and what it only places."""
    return {
        body_of_frame(frame, graph) for frame in uris(graph.objects(node, URI_KC_EXT_PRED_ROOT))
    }


def is_attached(body: URIRef, graph: Graph) -> bool:
    """Whether any joint holds this body, which is what makes it part of a tree."""
    return any(
        typed(graph.subjects(URI_KC_PRED_BETWEEN_ATTACHMENTS, frame), URI_KC_TYPE_JOINT, graph)
        for frame in uris(graph.objects(body, URI_GEOM_PRED_SIMPLICES))
    )


@dataclass
class Mount:
    """Where a body is fixed to its parent body: that body, and the frame on each the fixed joint
    joins."""

    parent_body: URIRef
    frame_on_parent_body: URIRef
    frame_on_mounted_body: URIRef


class KinematicGraphModel(ModelBase):
    """The kinematics of one scene: its trees, and the free bodies it places itself.

    A graph states a root for every body no joint attaches, which is what says the body is
    this graph's and not another's. A tree stands on one of them; the rest are only placed.
    """

    trees: tuple[KinematicTreeModel, ...]
    free_bodies: dict[URIRef, RigidBodyModel]
    trees_under_graph: tuple[ComposedTree, ...]
    anchor: FrameModel
    tree_of: dict[URIRef, KinematicTreeModel]
    pose_coords: dict[URIRef, PoseCoordModel]
    joint_poses: dict[URIRef, bool]
    sampled_coords: dict[URIRef, bool]
    graph: Graph

    def __init__(
        self,
        kgraph_id: URIRef,
        graph: Graph,
        trees: list[KinematicTreeModel] | None = None,
    ) -> None:
        super().__init__(node_id=kgraph_id, graph=graph)
        self.graph = graph
        if URI_GEOM_TYPE_KGRAPH not in self.types:
            raise TypeError(f"{self} is not a KinematicGraph")

        anchor = ensure_one_obj_uri(graph=graph, subject=self.id, predicate=URI_KC_EXT_PRED_ANCHOR)
        if anchor is None:
            raise ConstraintViolation(
                "kinematics",
                f"kinematic graph '{self.id}' has no anchor -- nothing says where it stands",
            )
        self.anchor = FrameModel(anchor, graph)

        roots = root_bodies(self.id, graph)
        built = kinematic_trees(graph) if trees is None else trees
        self.trees = tuple(tree for tree in built if tree.root in roots)
        self.tree_of = {body: tree for tree in self.trees for body in tree.bodies}

        index = built[0] if built else _KinematicIndex(graph)
        self.pose_coords = index.pose_coords
        self.joint_poses = index.joint_poses
        self.sampled_coords = index.sampled_coords

        # a jointed body belongs to its tree; the rest are placed, not articulated
        self.free_bodies = {
            body: RigidBodyModel(body, graph, self.pose_coords, self.sampled_coords)
            for body in sorted(roots, key=str)
            if not is_attached(body, graph)
        }

        trees_under_graph = []
        for tree in self.trees:
            top_level_tree = tree.composed_trees[tree.id]
            # the graph's own component is the graph, so the trees composed into it sit under it
            trees_under_graph.extend(
                top_level_tree.composes if tree.id == self.id else [top_level_tree]
            )
        self.trees_under_graph = tuple(trees_under_graph)

    def pose_in_anchor(
        self, frame: URIRef, *, roots_being_placed: frozenset[URIRef] = frozenset()
    ) -> RigidTransform | list[PoseCoordModel] | None:
        """Resolve the pose of a frame relative to the graph's anchor frame.

        Use intra-body pose relations, fixed joints and inter-body placement
        relations. For inter-body placements, resolve the transformation directly
        to the placement frame rather than through the body's root frame.
        Prefer fully sampled inter-body placement paths.

        Returns:
            The rigid transformation, a list of unsampled pose coordinates
            required by the selected path, or None if no supported placement
            path exists.

        After sampling or resetting coordinate values, the caller must
        invalidate each corresponding entry using sampled_coords.pop(coord.id, None).
        """
        graph, anchor = self.graph, self.anchor.id
        if frame == anchor:
            return RigidTransform.identity()
        if (None, URI_GEOM_PRED_SIMPLICES, frame) not in graph:
            return None
        body = body_of_frame(frame, graph)
        tree = self.tree_of.get(body)
        model = tree.bodies[body] if tree is not None else self.free_bodies.get(body)
        if model is None:
            return None

        reference, bodies = model.root_frame.id, [model]
        if tree is not None:
            bodies = tree.bodies.values()
            reference = (
                anchor if body_of_frame(anchor, graph) in tree.bodies else tree.root_frame.id
            )
            body_in_reference = tree.pose_through_fixed_joints(
                model.root_frame.id, reference, graph
            )
            if body_in_reference is None:
                return None

        on_body = resolve_pose(
            frame, model.root_frame.id, graph, model.poses, self.pose_coords, self.sampled_coords
        )
        if on_body is not None and tree is not None and reference == anchor:
            return tree.pose_through_fixed_joints(frame, anchor, graph)
        if anchor in model.frames:
            in_anchor = resolve_pose(
                frame, anchor, graph, model.poses, self.pose_coords, self.sampled_coords
            )
            if in_anchor is not None:
                return in_anchor
        # Consider only direct placement relations if no path to the body's root frame exists.
        being_placed = frame if on_body is None else reference
        if being_placed in roots_being_placed:
            return None
        placements = (
            [(model, frame)]
            if on_body is None
            else [(body, placed) for body in bodies for placed in body.frames]
        )
        unsampled_placement = None
        for placed_body, placed in placements:
            poses_of = relation_neighbors(placed, URI_GEOM_TYPE_POSE, graph, reverse=False)
            poses_wrt = relation_neighbors(placed, URI_GEOM_TYPE_POSE, graph, reverse=True)
            for neighbour, pose in poses_of + poses_wrt:
                # Exclude pose relations between moving-joint attachment frames.
                if not self.joint_poses.get(pose, True):
                    continue
                if on_body is not None and pose in placed_body.poses:
                    continue
                neighbour_in_anchor = self.pose_in_anchor(
                    neighbour, roots_being_placed=roots_being_placed | {being_placed}
                )
                if neighbour_in_anchor is None:
                    continue
                body_root, body_poses = placed_body.root_frame.id, placed_body.poses
                in_placed = None
                if placed_body is model:
                    in_placed = resolve_pose(
                        frame, placed, graph, body_poses, self.pose_coords, self.sampled_coords
                    )
                elif (
                    find_relation_path(
                        placed,
                        body_root,
                        URI_GEOM_TYPE_POSE,
                        graph,
                        reverse=True,
                        relations=body_poses,
                    )
                    is not None
                ):
                    in_placed = tree.pose_through_fixed_joints(frame, placed, graph)
                if in_placed is None:
                    continue
                placed_in_neighbour = resolve_pose(
                    placed, neighbour, graph, {pose}, self.pose_coords, self.sampled_coords
                )
                steps = (in_placed, placed_in_neighbour, neighbour_in_anchor)
                unsampled = [coord for step in steps if isinstance(step, list) for coord in step]
                if not unsampled:
                    return neighbour_in_anchor * placed_in_neighbour * in_placed
                unsampled_placement = unsampled_placement or unsampled
        return unsampled_placement

    def mount(self, body: URIRef) -> Mount | None:
        """The body's fixed parent joint, or None if it has none."""
        tree = self.tree_of.get(body)
        if tree is None or body not in tree.parent_joint:
            return None
        joint = tree.joints[tree.parent_joint[body]]
        if isinstance(joint, RevoluteJointModel):
            return None
        parent = tree.parent[body]
        return Mount(parent, joint.frame_on(parent), joint.frame_on(body))


def kinematic_graphs(
    graph: Graph,
    trees: list[KinematicTreeModel] | None = None,
) -> list[KinematicGraphModel]:
    """Every kinematic graph the scene declares, with the trees below each already built."""
    if trees is None:
        trees = kinematic_trees(graph)
    return [
        KinematicGraphModel(kgraph_id, graph, trees)
        for kgraph_id in sorted(uris(graph.subjects(RDF.type, URI_GEOM_TYPE_KGRAPH)), key=str)
    ]
