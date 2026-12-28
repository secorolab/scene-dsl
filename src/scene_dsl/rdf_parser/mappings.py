# SPDX-License-Identifier: MPL-2.0
"""What a model maps a scene's bodies, trees and sensors to."""

from __future__ import annotations

from dataclasses import dataclass

from rdf_utils.models.common import ModelBase, get_node_types
from rdf_utils.models.vocab import (
    URI_EXEC_PRED_HAS_MAPPING,
    URI_EXEC_PRED_MAPS,
    URI_EXEC_PRED_MODEL_ENTITY,
    URI_GEOM_TYPE_KTREE,
    URI_GEOM_TYPE_RIGID_BODY,
)
from rdflib import Graph, URIRef
from rdflib.namespace import SOSA, split_uri

from scene_dsl.rdf_parser.common import ensure_one_obj_literal, ensure_one_obj_uri

MAPPABLE_TYPES = {URI_GEOM_TYPE_RIGID_BODY, URI_GEOM_TYPE_KTREE}


@dataclass
class ModelMapping:
    """What a model maps a body, tree or sensor to; a sensor mapping may name one quantity
    the sensor observes."""

    id: URIRef
    model_id: URIRef
    target_id: URIRef
    target_type: URIRef
    entity: str | None = None
    observes: URIRef | None = None

    def body_resource(self, body: URIRef) -> tuple[URIRef, str]:
        """Return the model resource and entity name for a body."""
        # a tree mapping names the tree, so its bodies keep their own names
        entity = self.entity if self.target_id == body else None
        return self.model_id, entity or split_uri(body)[1]


@dataclass
class MappedModel:
    """A model mapping, and the scene object or agent whose model declares it.

    element is None when a model of the scene itself declares the mapping.
    """

    element: URIRef | None
    mapping: ModelMapping


def get_model_mapping(mapping_id: URIRef, model_id: URIRef, graph: Graph) -> ModelMapping:
    target_uri = ensure_one_obj_uri(graph=graph, subject=mapping_id, predicate=URI_EXEC_PRED_MAPS)
    if target_uri is None:
        raise ValueError(f"mapping '{mapping_id}' does not map to an URI target")

    target_types = get_node_types(graph=graph, node_id=target_uri) & (
        MAPPABLE_TYPES | {SOSA.Sensor}
    )
    if len(target_types) != 1:
        raise ValueError(
            f"mapping '{mapping_id}' target '{target_uri}' must be one body, tree or sensor"
        )

    entity_literal = ensure_one_obj_literal(
        graph=graph, subject=mapping_id, predicate=URI_EXEC_PRED_MODEL_ENTITY
    )

    entity = None
    if entity_literal is not None:
        entity = entity_literal.toPython()

        if not isinstance(entity, str):
            raise TypeError(f"mapping '{mapping_id}' entity must be a string")

    return ModelMapping(
        mapping_id,
        model_id,
        target_uri,
        target_types.pop(),
        entity=entity,
        observes=ensure_one_obj_uri(graph=graph, subject=mapping_id, predicate=SOSA.observes),
    )


def load_attr_model_mappings(graph: Graph, model: ModelBase, **kwargs: object) -> None:
    mappings = []
    targets = set()
    for mapping_id in graph.objects(model.id, URI_EXEC_PRED_HAS_MAPPING):
        if not isinstance(mapping_id, URIRef):
            raise TypeError(f"model '{model}' has non-URI mapping: {mapping_id}")
        mapping = get_model_mapping(mapping_id, model.id, graph)
        if (mapping.target_id, mapping.observes) in targets:
            raise ValueError(f"multiple mappings found for target {mapping.target_id}")
        targets.add((mapping.target_id, mapping.observes))
        mappings.append(mapping)
    model.set_attr(URI_EXEC_PRED_HAS_MAPPING, tuple(mappings))


def get_model_mappings(
    model: ModelBase, target_type: URIRef | None = None
) -> tuple[ModelMapping, ...]:
    """The mappings `load_attr_model_mappings` read from the graph for the model.

    Parameters:
        model: the model whose mappings to return
        target_type: if given, only the mappings whose target has this type,
            e.g. `URI_GEOM_TYPE_KTREE`

    Returns:
        The mappings; empty when they were never read for this model, or none has the target type.
    """
    if not model.has_attr(URI_EXEC_PRED_HAS_MAPPING):
        return ()
    mappings = model.get_attr(URI_EXEC_PRED_HAS_MAPPING)
    if not isinstance(mappings, tuple) or not all(
        isinstance(mapping, ModelMapping) for mapping in mappings
    ):
        raise TypeError(f"model '{model}' has mappings of the wrong kind")
    if target_type is None:
        return mappings
    return tuple(mapping for mapping in mappings if mapping.target_type == target_type)
