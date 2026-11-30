# SPDX-License-Identifier: MPL-2.0
from itertools import chain

from rdf_utils.models.common import AttrLoaderProtocol, ModelBase, ModelLoader
from rdf_utils.models.geom_rel import FrameModel
from rdf_utils.models.python import load_py_module_attr
from rdf_utils.models.vocab import (
    URI_AGN_PRED_HAS_AGN_MODEL,
    URI_AGN_PRED_OF_AGN,
    URI_AGN_TYPE_MOD_AGN,
    URI_ENV_PRED_HAS_OBJ_MODEL,
    URI_ENV_PRED_OF_OBJ,
    URI_ENV_TYPE_MOD_OBJ,
    URI_EXEC_PRED_HAS_CONFIG,
    URI_EXEC_PRED_HAS_KINEMATICS,
    URI_EXEC_PRED_HAS_MAPPING,
    URI_EXEC_PRED_HAS_MODELLED_AGN,
    URI_EXEC_PRED_HAS_MODELLED_OBJ,
    URI_EXEC_PRED_MODEL,
    URI_EXEC_TYPE_SCENE_INST,
    URI_GEOM_TYPE_KTREE,
    URI_GEOM_TYPE_RIGID_BODY,
)
from rdflib import DCTERMS, RDF, Graph, URIRef
from rdflib.namespace import SOSA

from scene_dsl.rdf_parser.common import ensure_one_obj_uri, load_attr_has_config
from scene_dsl.rdf_parser.kinematics import (
    MAPPABLE_TYPES,
    KinematicGraphModel,
    KinematicMapping,
    MappedModel,
    RigidBodyModel,
    get_kinematic_mapping,
    get_kinematic_mappings,
    load_attr_kinematic_mappings,
    root_frame_of,
)
from scene_dsl.rdf_parser.scene import SceneModel
from scene_dsl.rdf_parser.sensors import CameraModel, SensorModel
from scene_dsl.rdf_parser.vocab import URI_BDD_PRED_OF_SCENE, URI_SENS_TYPE_CAMERA

DEFAULT_MODEL_LOADERS: tuple[AttrLoaderProtocol, ...] = (
    load_py_module_attr,
    load_attr_has_config,
    load_attr_kinematic_mappings,
)


class SceneInstanceModel(ModelBase):
    models: dict[URIRef, ModelBase]
    scene_model: SceneModel
    object_models: dict[URIRef, dict[URIRef, ModelBase]]
    agent_models: dict[URIRef, dict[URIRef, ModelBase]]
    agent_sensors: dict[URIRef, dict[URIRef, SensorModel]]
    mappings: list[MappedModel]
    mappings_by_target: dict[URIRef, list[MappedModel]]
    located: set[URIRef]
    kgraph: URIRef | None

    def __init__(
        self,
        scn_inst_id: URIRef,
        graph: Graph,
        loaders: list[AttrLoaderProtocol] | None = None,
        scene_model: SceneModel | None = None,
    ) -> None:
        super().__init__(node_id=scn_inst_id, graph=graph)

        if URI_EXEC_TYPE_SCENE_INST not in self.types:
            raise TypeError(f"node '{scn_inst_id.n3(self._ns_manager)}' is not a SceneInstance")

        scene_id = ensure_one_obj_uri(
            graph=graph,
            subject=self.id,
            predicate=URI_BDD_PRED_OF_SCENE,
        )
        if scene_id is None:
            raise ValueError(f"SceneInstance '{self.id}' does not link to a scene")
        if scene_model is not None and scene_model.id != scene_id:
            raise ValueError(
                f"SceneInstance '{self.id}' links to scene '{scene_id}', "
                f"not supplied scene '{scene_model.id}'"
            )
        self.scene_model = (
            SceneModel(graph=graph, scene_id=scene_id) if scene_model is None else scene_model
        )
        self.kgraph = ensure_one_obj_uri(
            graph=graph, subject=self.id, predicate=URI_EXEC_PRED_HAS_KINEMATICS
        )

        model_loader = ModelLoader()
        for loader in DEFAULT_MODEL_LOADERS if loaders is None else loaders:
            model_loader.register(loader)

        self.models = self._load_models(
            graph=graph,
            model_loader=model_loader,
            owner_id=self.id,
            predicate=URI_EXEC_PRED_MODEL,
        )

        self.object_models = self._load_element_models(
            graph=graph,
            model_loader=model_loader,
            has_modelled_pred=URI_EXEC_PRED_HAS_MODELLED_OBJ,
            has_modelled_type=URI_ENV_TYPE_MOD_OBJ,
            of_elem_pred=URI_ENV_PRED_OF_OBJ,
            has_model_pred=URI_ENV_PRED_HAS_OBJ_MODEL,
        )
        self.agent_models = self._load_element_models(
            graph=graph,
            model_loader=model_loader,
            has_modelled_pred=URI_EXEC_PRED_HAS_MODELLED_AGN,
            has_modelled_type=URI_AGN_TYPE_MOD_AGN,
            of_elem_pred=URI_AGN_PRED_OF_AGN,
            has_model_pred=URI_AGN_PRED_HAS_AGN_MODEL,
        )

        self.agent_sensors = {}
        for modelled_id in graph.objects(self.id, URI_EXEC_PRED_HAS_MODELLED_AGN):
            agent_id = graph.value(modelled_id, URI_AGN_PRED_OF_AGN)
            sensors = self.agent_sensors.setdefault(agent_id, {})
            for sensor_id in graph.objects(modelled_id, SOSA.hosts):
                sensor_type = (
                    CameraModel
                    if (sensor_id, RDF.type, URI_SENS_TYPE_CAMERA) in graph
                    else SensorModel
                )
                sensors[sensor_id] = sensor_type(sensor_id, graph, self.agent_models[agent_id])

        self.mappings = [
            MappedModel(element, mapped, mapping)
            # an object's or agent's mapping comes before the scene's copy of its selection
            for element, models in chain(
                self.object_models.items(), self.agent_models.items(), [(None, self.models)]
            )
            for mapped in models.values()
            if mapped.has_attr(URI_EXEC_PRED_HAS_MAPPING)
            for mapping in get_kinematic_mappings(mapped)
        ]
        self.mappings_by_target = {}
        for each in self.mappings:
            self.mappings_by_target.setdefault(each.mapping.target_id, []).append(each)
        self.located = {
            each.model.id
            for each in self.mappings
            if (each.model.id, DCTERMS.source, None) in graph
        }

    def mapped_model(self, body: URIRef, kgraph: KinematicGraphModel) -> MappedModel | None:
        """The mapping of the body, else its composing model's."""
        own = self.mappings_by_target.get(body)
        return own[0] if own else self.composing_model(body, kgraph)

    def composing_model(self, body: URIRef, kgraph: KinematicGraphModel) -> MappedModel | None:
        """The located tree mapping of the innermost tree holding the body."""
        kinematic_tree = kgraph.tree_of.get(body)
        if kinematic_tree is None:
            return None
        body_tree = kinematic_tree.composed_trees.get(
            kinematic_tree.defining_tree_by_body.get(body)
        )
        if body_tree is None:
            return None
        for composing_tree in body_tree.composing_trees():
            for each in self.mappings_by_target.get(composing_tree.id, ()):
                located = each.model.id in self.located
                if located and each.mapping.target_type == URI_GEOM_TYPE_KTREE:
                    return each
        return None

    def get_body_for_resource_entity(self, name: str, graph: Graph) -> RigidBodyModel | None:
        matched_ids = [
            mapping.target_id
            for model in self.models.values()
            for mapping in get_kinematic_mappings(model, URI_GEOM_TYPE_RIGID_BODY)
            if mapping.entity == name
        ]

        if not matched_ids:
            return None

        if len(matched_ids) > 1:
            raise ValueError(f"entity name '{name}' matched multiple bodies: {matched_ids}")

        return RigidBodyModel(body_id=matched_ids[0], graph=graph)

    def resolve_modelled_element_id(self, element_id: URIRef) -> URIRef | None:
        """Resolve an explicit element or a workspace containing one modelled object."""
        if element_id in self.object_models or element_id in self.agent_models:
            return element_id
        if element_id not in self.scene_model.workspaces:
            return None

        targets = [
            obj_id
            for obj_id in self.scene_model.iter_workspace_objects(element_id)
            if obj_id in self.object_models
        ]
        if len(targets) != 1:
            raise ValueError(
                f"workspace target '{element_id.n3(self._ns_manager)}' has "
                f"{len(targets)} modelled objects; use an explicit object target"
            )
        return targets[0]

    def resolve_element_root_frame(
        self,
        element_id: URIRef,
        resource_types: set[URIRef],
        graph: Graph,
    ) -> tuple[ModelBase, KinematicMapping, FrameModel] | None:
        """Resolve one compatible resource, mapping, and root frame for an element."""
        models = self.object_models.get(element_id)
        if models is None:
            models = self.agent_models.get(element_id)
        if models is None:
            return None

        resources = [model for model in models.values() if model.types & resource_types]
        if not resources:
            return None
        if len(resources) != 1:
            raise ValueError(f"element '{element_id}' has ambiguous compatible resources")

        resource = resources[0]
        mappings = [
            mapping
            for mapping in get_kinematic_mappings(resource)
            if mapping.target_type in MAPPABLE_TYPES
        ]
        if not mappings:
            return None
        if len(mappings) != 1:
            raise ValueError(f"resource '{resource.id}' has ambiguous kinematic mappings")

        mapping = mappings[0]
        return resource, mapping, root_frame_of(mapping.target_id, graph)

    def _load_models(
        self,
        graph: Graph,
        model_loader: ModelLoader,
        owner_id: URIRef,
        predicate: URIRef,
    ) -> dict[URIRef, ModelBase]:
        models = {}

        for model_id in graph.objects(subject=owner_id, predicate=predicate):
            if not isinstance(model_id, URIRef):
                raise TypeError(
                    f"Model owner ({owner_id.n3(self._ns_manager)})'s model ID is not a URIRef: {model_id}"
                )

            model = ModelBase(node_id=model_id, graph=graph)
            model_loader.load_attributes(graph=graph, model=model)
            models[model_id] = model

        return models

    def _load_element_models(
        self,
        graph: Graph,
        model_loader: ModelLoader,
        has_modelled_pred: URIRef,
        has_modelled_type: URIRef,
        of_elem_pred: URIRef,
        has_model_pred: URIRef,
    ) -> dict[URIRef, dict[URIRef, ModelBase]]:
        elements: dict[URIRef, dict[URIRef, ModelBase]] = {}
        configured: dict[URIRef, URIRef] = {}
        modelled_type_rep = has_modelled_type.n3(self._ns_manager)
        for modelled_id in graph.objects(subject=self.id, predicate=has_modelled_pred):
            if not isinstance(modelled_id, URIRef):
                raise TypeError(f"SceneInstance '{self.id}' has non-URI {modelled_type_rep}")
            modelled_id_rep = modelled_id.n3(self._ns_manager)
            if (modelled_id, RDF.type, has_modelled_type) not in graph:
                raise TypeError(f"{modelled_type_rep} '{modelled_id_rep}' has the wrong type")

            element_id = ensure_one_obj_uri(
                graph=graph, subject=modelled_id, predicate=of_elem_pred
            )
            if element_id is None:
                raise ValueError(
                    f"{modelled_type_rep} '{modelled_id_rep}' doens't link to a scene element"
                )

            elem_models = elements.setdefault(element_id, {})
            selected_mapping_ids = set(graph.objects(modelled_id, URI_EXEC_PRED_HAS_MAPPING))
            for model_id in graph.objects(modelled_id, has_model_pred):
                if not isinstance(model_id, URIRef):
                    raise TypeError(f"{modelled_type_rep} '{modelled_id}' has a non-URI model")
                if model_id in elem_models:
                    continue

                model = ModelBase(node_id=model_id, graph=graph)
                model_loader.load_attributes(graph=graph, model=model)
                selected = selected_mapping_ids & set(
                    graph.objects(model_id, URI_EXEC_PRED_HAS_MAPPING)
                )
                if selected:
                    model.set_attr(
                        URI_EXEC_PRED_HAS_MAPPING,
                        tuple(get_kinematic_mapping(mapping_id, graph) for mapping_id in selected),
                    )
                if model.has_attr(URI_EXEC_PRED_HAS_CONFIG):
                    previous = configured.get(element_id)
                    if previous is not None:
                        raise ValueError(
                            f"Scene element '{element_id.n3(self._ns_manager)}' has multiple model configurations"
                        )
                    configured[element_id] = model_id
                elem_models[model_id] = model

        return elements
