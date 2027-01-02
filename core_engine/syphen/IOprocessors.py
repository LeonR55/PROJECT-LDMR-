from __future__ import annotations
from copy import deepcopy
from dataclasses import dataclass, field
from enum import Enum, auto
from math import isfinite
from types import MappingProxyType
from typing import Any, Iterable, Optional, Callable, Sequence, Union, Mapping, Set
from abc import ABC, abstractmethod
from uuid import uuid4, UUID

import numpy as np


class Token:

    def __init__(self, charged : bool = False, label: Optional[str] = None):
        pass
        

class FlowCohort(Token):
    """A routed token representing a homogeneous group of discrete agents."""

    def __init__(
        self,
        systemic_space: SystemicSpace,
        population: int,
        attributes: Optional[Mapping[str, StateValue]] = None,
        label: Optional[str] = None,
    ) -> None:
        if isinstance(population, bool) or not isinstance(population, int) or population <= 0:
            raise ValueError("population debe ser un entero positivo.")
        super().__init__(systemic_space, label=label)
        if not isinstance(self.charge, SystemState):
            raise RuntimeError("Una cohorte requiere un SystemState.")
        self.population = population
        self.attribute_elements: dict[str, UUID] = {}
        for name, value in (attributes or {}).items():
            if not name or not name.strip():
                raise ValueError("Los atributos de una cohorte requieren nombres.")
            if isinstance(value, (str, bool, Enum)):
                element = DiscreteStateElement(
                    systemic_space,
                    name,
                    initial_value=value,
                )
            elif isinstance(value, (int, float, np.number)):
                if not np.isfinite(value):
                    raise ValueError(f"El atributo '{name}' debe ser finito.")
                element = VariableElement(systemic_space, name, float(value))
            else:
                raise TypeError(
                    "Los atributos de cohorte deben ser valores escalares numéricos o categóricos."
                )
            self.charge.add_element(element.identificator.id)
            self.attribute_elements[name] = element.identificator.id

class Port(Entity):

    def __init__(self, systemic_space : SystemicSpace, destination : UUID) -> None:

        super().__init__(systemic_space = systemic_space)
        self.identificator : Identification = Identification(entity = Ontology.EntityType.PORT)
        self.space_auto_registry()

        self.token_queue : dict[UUID, Token] = {}
        self.destination_processor : UUID = destination

        self.validate_destination(destination)

    def validate_destination(self, sor_processor : UUID) -> None:
        if not isinstance(self.systemic_space.get(sor_processor), SystemProcessor):
            raise KeyError("Only system processors can be assigned")
        
    def clear_out_port(self) -> None:
        destination : SystemProcessor = self.systemic_space.get(self.destination_processor)
        for token_id, token in tuple(self.token_queue.items()):
            destination.receive_token(token_id, token)
            del self.token_queue[token_id]

class SystemProcessor(Entity):

    def __init__(self, systemic_space : SystemicSpace) -> None:

        super().__init__(systemic_space = systemic_space)
        self.identificator : Identification = Identification(entity = Ontology.EntityType.SYSTEM_PROCESSOR)
        self.space_auto_registry()

        self.ports : dict[UUID, Port] = {}
        self.token_deposit : dict[UUID, Token] = {}
        self.system_state: Optional[SystemState] = None
        self.system_id: Optional[UUID] = None

    def add_port(self, port : UUID) -> None:
        if not isinstance(self.systemic_space.get(port), Port):
            raise KeyError("The provided id does not correspond to any port")
        self.ports[port] = self.systemic_space.get(port)

    def bind_state(self, state: SystemState) -> None:
        if state.systemic_space is not self.systemic_space:
            raise ValueError("El estado del procesador debe pertenecer al mismo espacio.")
        self.system_state = state

    def receive_token(self, token_id: UUID, token: Token) -> None:
        if token.identificator.id != token_id:
            raise ValueError("El ID no coincide con el token recibido.")
        if token.systemic_space is not self.systemic_space:
            raise ValueError("El token pertenece a otro SystemicSpace.")
        if token_id in self.token_deposit:
            raise ValueError("El procesador ya contiene este token.")
        self.token_deposit[token_id] = token

    "GENERATIVE DYNAMICS"
    def generate_token(self, charged: bool = False, label: Optional[str] = None) -> Token:
        genesis_token = Token(
            systemic_space=self.systemic_space,
            charged=charged,
            label=label,
        )
        self.token_deposit[genesis_token.identificator.id] = genesis_token
        return genesis_token

    def generate_cohort(
        self,
        population: int,
        attributes: Optional[Mapping[str, StateValue]] = None,
        label: Optional[str] = None,
    ) -> FlowCohort:
        cohort = FlowCohort(
            self.systemic_space,
            population,
            attributes,
            label,
        )
        self.token_deposit[cohort.identificator.id] = cohort
        return cohort

    def merge_cohorts(self, cohort_ids: Sequence[UUID]) -> FlowCohort:
        identifiers = tuple(cohort_ids)
        if len(identifiers) < 2 or len(set(identifiers)) != len(identifiers):
            raise ValueError("merge_cohorts requiere al menos dos IDs únicos.")
        cohorts = []
        for cohort_id in identifiers:
            cohort = self.token_deposit.get(cohort_id)
            if not isinstance(cohort, FlowCohort):
                raise KeyError("Todas las cohortes deben estar depositadas aquí.")
            cohorts.append(cohort)
        reference_state = cohorts[0].charge
        if not isinstance(reference_state, SystemState):
            raise RuntimeError("Una cohorte dejó de contener un SystemState.")
        reference_values = {
            element.name: reference_state.read_element(element_id)
            for element_id, element in reference_state.elements.items()
            if isinstance(element, (VariableElement, DiscreteStateElement))
        }
        for cohort in cohorts[1:]:
            state = cohort.charge
            if not isinstance(state, SystemState):
                raise RuntimeError("Una cohorte dejó de contener un SystemState.")
            values = {
                element.name: state.read_element(element_id)
                for element_id, element in state.elements.items()
                if isinstance(element, (VariableElement, DiscreteStateElement))
            }
            if values != reference_values:
                raise ValueError("Solo se pueden fusionar cohortes con el mismo estado.")
        cohorts[0].population = sum(cohort.population for cohort in cohorts)
        for cohort in cohorts[1:]:
            self.token_deposit.pop(cohort.identificator.id)
        return cohorts[0]

    def split_cohort(
        self,
        cohort_id: UUID,
        population: int,
        label: Optional[str] = None,
    ) -> FlowCohort:
        cohort = self.token_deposit.get(cohort_id)
        if not isinstance(cohort, FlowCohort):
            raise KeyError("La cohorte debe estar depositada en este processor.")
        if (
            isinstance(population, bool)
            or not isinstance(population, int)
            or population <= 0
            or population >= cohort.population
        ):
            raise ValueError(
                "population debe ser positivo y menor que la cohorte original."
            )
        state = cohort.charge
        if not isinstance(state, SystemState):
            raise RuntimeError("Una cohorte dejó de contener un SystemState.")
        attributes: dict[str, StateValue] = {}
        for element_id, element in state.elements.items():
            if isinstance(element, VariableElement):
                attributes[element.name] = state.read_value(element_id)
            elif isinstance(element, DiscreteStateElement):
                attributes[element.name] = state.read_discrete_value(element_id)
        split = self.generate_cohort(population, attributes, label)
        split_state = split.charge
        if not isinstance(split_state, SystemState):
            raise RuntimeError("La cohorte dividida debe contener un SystemState.")
        for element in state.elements.values():
            if not isinstance(element, (VariableElement, DiscreteStateElement)):
                continue
            split_element_id = split.attribute_elements[element.name]
            split_element = split_state.elements[split_element_id]
            if isinstance(element, VariableElement) and isinstance(
                split_element,
                VariableElement,
            ):
                split_element.constraints = element.constraints
            elif isinstance(element, DiscreteStateElement) and isinstance(
                split_element,
                DiscreteStateElement,
            ):
                split_element.allowed_values = element.allowed_values
        cohort.population -= population
        return split


    "CONSERVATIVE DYNAMICS"
    def store_token(self, token_id : UUID) -> None:
        if not isinstance(self.systemic_space.get(token_id), Token):
            raise KeyError("Can only store Tokens")
        self.token_deposit[token_id] = self.systemic_space.get(token_id)

    def emit_token(self, token_id: UUID, port : UUID) -> None:
        emission_port : Port = self.ports[port]
        emission_port.token_queue[token_id] = self.token_deposit[token_id]
        self.token_deposit.pop(token_id)

    def obliterate_token(self, token_id : UUID) -> None:
        self.token_deposit.pop(token_id)
