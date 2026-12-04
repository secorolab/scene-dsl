# SPDX-License-Identifier: MPL-2.0
from collections.abc import Iterable
from math import isfinite, pi

from rdf_utils.models.common import ModelBase
from rdf_utils.models.vocab import (
    URI_QUDT_PRED_UNIT,
    URI_QUDT_PRED_VALUE,
    URI_QUDT_UNIT_DEG,
    URI_QUDT_UNIT_RAD,
)
from rdflib import Graph, Literal, URIRef
from rdflib.namespace import SOSA

from scene_dsl.rdf_parser.mappings import get_model_mappings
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
    """A sensor an agent hosts, with every quantity it observes and the entity in the agent's
    model that produces it, when a model maps one; None otherwise. A mapping of the whole
    sensor names the entity of every quantity it observes."""

    frame: URIRef
    update_rate: float
    observes: dict[URIRef, str | None]

    def __init__(self, sensor_id: URIRef, graph: Graph, models: Iterable[ModelBase]) -> None:
        super().__init__(node_id=sensor_id, graph=graph)
        self.frame = graph.value(self.id, URI_SENS_PRED_FRAME)
        self.update_rate = get_update_rate(graph, self)
        self.observes = dict.fromkeys(graph.objects(self.id, SOSA.observes))
        for model in models:
            for mapping in get_model_mappings(model, SOSA.Sensor):
                if mapping.target_id != self.id:
                    continue
                if mapping.observes is not None and mapping.observes not in self.observes:
                    raise ValueError(
                        f"model '{model.id}' maps '{mapping.observes}' of sensor '{self.id}', "
                        "which the sensor does not observe"
                    )
                for observed in (mapping.observes,) if mapping.observes else list(self.observes):
                    self.observes[observed] = mapping.entity


class CameraModel(SensorModel):
    """A camera, with its field of view in radians."""

    kind: URIRef
    width: int
    height: int
    fov: float

    def __init__(self, sensor_id: URIRef, graph: Graph, models: Iterable[ModelBase]) -> None:
        super().__init__(sensor_id=sensor_id, graph=graph, models=models)
        fov = graph.value(self.id, URI_SENS_PRED_FIELD_OF_VIEW)
        self.kind = graph.value(self.id, URI_SENS_PRED_CAMERA_KIND)
        self.width = graph.value(self.id, URI_SENS_PRED_RESOLUTION_WIDTH).toPython()
        self.height = graph.value(self.id, URI_SENS_PRED_RESOLUTION_HEIGHT).toPython()
        self.fov = (
            graph.value(fov, URI_QUDT_PRED_VALUE).toPython()
            * ANGLE_IN_RAD[graph.value(fov, URI_QUDT_PRED_UNIT)]
        )
