# SPDX-License-Identifier: MPL-2.0
from collections.abc import Container
from math import isfinite, pi

from rdf_utils.models.common import ModelBase
from rdf_utils.models.vocab import (
    URI_EXEC_PRED_HAS_MAPPING,
    URI_EXEC_PRED_MAPS,
    URI_EXEC_PRED_MODEL_ENTITY,
    URI_QUDT_PRED_UNIT,
    URI_QUDT_PRED_VALUE,
    URI_QUDT_UNIT_DEG,
    URI_QUDT_UNIT_RAD,
)
from rdflib import Graph, Literal, URIRef
from rdflib.namespace import SOSA

from scene_dsl.rdf_parser.vocab import (
    URI_SENS_PRED_CAMERA_KIND,
    URI_SENS_PRED_FIELD_OF_VIEW,
    URI_SENS_PRED_FRAME,
    URI_SENS_PRED_RESOLUTION_HEIGHT,
    URI_SENS_PRED_RESOLUTION_WIDTH,
    URI_SENS_PRED_UPDATE_RATE,
)

ANGLE_IN_RAD = {URI_QUDT_UNIT_RAD: 1.0, URI_QUDT_UNIT_DEG: pi / 180.0}


def get_update_rate(graph: Graph, model: ModelBase) -> float:
    value = graph.value(model.id, URI_SENS_PRED_UPDATE_RATE, any=False)
    if isinstance(value, URIRef):
        value = graph.value(value, URI_QUDT_PRED_VALUE, any=False)
    rate = value.toPython() if isinstance(value, Literal) else None
    if (
        isinstance(rate, bool)
        or not isinstance(rate, (int, float))
        or not isfinite(rate)
        or rate <= 0
    ):
        raise ValueError(f"model '{model.id}' has invalid update-rate: {rate}")
    return float(rate)


class SensorModel(ModelBase):
    """A sensor an agent hosts, with the model entity standing for it or for each quantity it
    observes."""

    frame: URIRef
    update_rate: float
    observes: set[URIRef]
    entities: dict[URIRef, str]  # keyed by the sensor itself or an observed quantity

    def __init__(self, sensor_id: URIRef, graph: Graph, models: Container[URIRef]) -> None:
        super().__init__(node_id=sensor_id, graph=graph)
        self.frame = graph.value(self.id, URI_SENS_PRED_FRAME)
        self.update_rate = get_update_rate(graph, self)
        self.observes = set(graph.objects(self.id, SOSA.observes))
        self.entities = {
            graph.value(mapping, SOSA.observes) or self.id: str(
                graph.value(mapping, URI_EXEC_PRED_MODEL_ENTITY)
            )
            for mapping in graph.subjects(URI_EXEC_PRED_MAPS, self.id)
            if graph.value(None, URI_EXEC_PRED_HAS_MAPPING, mapping) in models
        }


class CameraModel(SensorModel):
    """A camera, with its field of view in radians."""

    kind: URIRef
    width: int
    height: int
    fov: float

    def __init__(self, sensor_id: URIRef, graph: Graph, models: Container[URIRef]) -> None:
        super().__init__(sensor_id=sensor_id, graph=graph, models=models)
        fov = graph.value(self.id, URI_SENS_PRED_FIELD_OF_VIEW)
        self.kind = graph.value(self.id, URI_SENS_PRED_CAMERA_KIND)
        self.width = graph.value(self.id, URI_SENS_PRED_RESOLUTION_WIDTH).toPython()
        self.height = graph.value(self.id, URI_SENS_PRED_RESOLUTION_HEIGHT).toPython()
        self.fov = (
            graph.value(fov, URI_QUDT_PRED_VALUE).toPython()
            * ANGLE_IN_RAD[graph.value(fov, URI_QUDT_PRED_UNIT)]
        )
