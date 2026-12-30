# ==================================
# SYSTEMS PHYSICS ENGINE (SYPHEN)
# ==================================

""" Syphen, stands for Systemic Physics Engine, it´s functionality is to model systems through Topologies, 
States, Processes, Inputs and Outputs Processing and Semantics Domain powered by a set of specialized python libraries
 """

from __future__ import annotations
from collections.abc import Iterator, MutableMapping
from copy import deepcopy
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from enum import Enum, auto
from fractions import Fraction
from math import isfinite
from typing import ClassVar, Any, Optional, Callable, Optional, Sequence, Union, Mapping
from abc import ABC, abstractmethod
from uuid import uuid4, UUID

import networkx as nx
import numpy as np
import sympy as sym 
import scipy as sci
import simpy as sim

import matplotlib.pyplot as plt

# =================================
# ONTOLOGY BASE
# =================================

@dataclass
class Ontology:

    class EntityType(Enum):

        NOT_DEFINED = auto()

        SYSTEM_CATEGORY = auto()

        ELEMENT = auto()
        FUNCTION_ELEMENT = auto()
        SYSTEM_STATE = auto()

        SEMANTIC_STATE = auto()

        PROCESS = auto()
        PROCESS_VALUE = auto()
        PROCESS_EXPRESSION = auto()
        PROCESS_CONDITION = auto()
        PROCESS_TRIGGER = auto()
        PROCESS_ACTION = auto()

        SYSTEM_STRUCTURE = auto()
        SYSTEM_RELATION = auto()

        STATE_COUPLING_STRUCTURE = auto()
        STATE_COUPLING_RELATION = auto()

        FLOW_BUS_STRUCTURE = auto()
        FLOW_BUS_RELATION = auto()

        TOKEN = auto()
        PORT = auto()
        SYSTEM_PROCESSOR = auto()
                
        COMPONENT = auto()
        SYSTEM = auto()
        
        SPACE = auto()
    
@dataclass 
class Identification:

    id : UUID = field(init = False, default_factory = uuid4)
    entity : Optional[Ontology.EntityType] = None
    label : Optional[str] = None
    
class Entity(ABC):

    identificator : Identification

    def __init__(self, systemic_space : SystemicSpace) -> None:
        self.systemic_space : SystemicSpace = systemic_space        
        
    def space_auto_registry(self) -> None:
        self.systemic_space.create(self.identificator.id, self)

# =================================
# SEMANTICS
# =================================

"""CATEGORIES AND INSTANCES"""

@dataclass(frozen=True)
class CategoryConstraint:
    """Count and membership limits for a named category composition."""

    minimum: int = 0
    maximum: Optional[int] = None
    required_names: tuple[str, ...] = ()
    allowed_types: tuple[type, ...] = ()

    def __post_init__(self) -> None:
        if isinstance(self.minimum, bool) or not isinstance(self.minimum, int):
            raise TypeError("minimum debe ser un entero.")
        if self.maximum is not None and (
            isinstance(self.maximum, bool) or not isinstance(self.maximum, int)
        ):
            raise TypeError("maximum debe ser un entero o None.")
        if any(not isinstance(item_type, type) for item_type in self.allowed_types):
            raise TypeError("allowed_types debe contener tipos de Python.")
        if self.minimum < 0 or (
            self.maximum is not None and self.maximum < self.minimum
        ):
            raise ValueError("Los límites de la categoría son inconsistentes.")

    def validate(self, items: Mapping[Any, Any], subject: str) -> None:
        count = len(items)
        if count < self.minimum:
            raise ValueError(
                f"{subject} requiere al menos {self.minimum} elementos."
            )
        if self.maximum is not None and count > self.maximum:
            raise ValueError(
                f"{subject} permite como máximo {self.maximum} elementos."
            )
        names = {
            getattr(item, "name", None)
            or getattr(getattr(item, "identificator", None), "label", None)
            for item in items.values()
        }
        missing = set(self.required_names) - names
        if missing:
            raise ValueError(
                f"{subject} requiere los elementos: {', '.join(sorted(missing))}."
            )
        if self.allowed_types and any(
            not isinstance(item, self.allowed_types) for item in items.values()
        ):
            expected = ", ".join(item_type.__name__ for item_type in self.allowed_types)
            raise TypeError(f"Los elementos de {subject} deben ser de tipo {expected}.")

class CategoryGraphBuilder:

    def clone(
        self,
        template: System | Component,
        target_space: SystemicSpace,
    ) -> System | Component:
        instance = deepcopy(template, {id(template.systemic_space): target_space})
        entities = self.reachable_entities(instance)
        identifier_map = {
            entity.identificator.id: uuid4()
            for entity in entities
        }
        self.replace_identifiers(instance, identifier_map)
        self.prepare_entities(instance, entities, target_space)
        return instance

    def reachable_entities(self, root: Any) -> list[Entity]:
        found: list[Entity] = []
        visited: set[int] = set()

        def visit(value: Any) -> None:
            identity = id(value)
            if identity in visited or isinstance(value, SystemicSpace):
                return
            visited.add(identity)
            if isinstance(value, Entity):
                found.append(value)
            if isinstance(value, Mapping):
                for key, item in value.items():
                    visit(key)
                    visit(item)
            elif isinstance(value, (list, tuple, set, frozenset)):
                for item in value:
                    visit(item)
            elif isinstance(value, nx.MultiDiGraph):
                for item in vars(value).values():
                    visit(item)
            elif type(value).__module__ == __name__ and hasattr(value, "__dict__"):
                for name, item in vars(value).items():
                    if name != "systemic_space":
                        visit(item)

        visit(root)
        return found

    def replace_identifiers(
        self,
        root: Any,
        identifier_map: Mapping[UUID, UUID],
    ) -> None:
        visited: set[int] = set()

        def replace(value: Any) -> Any:
            if isinstance(value, UUID):
                return identifier_map.get(value, value)
            if isinstance(value, SystemicSpace):
                return value
            identity = id(value)
            if identity in visited:
                return value
            visited.add(identity)
            if isinstance(value, dict):
                items = [(replace(key), replace(item)) for key, item in value.items()]
                value.clear()
                value.update(items)
            elif isinstance(value, list):
                value[:] = [replace(item) for item in value]
            elif isinstance(value, set):
                items = {replace(item) for item in value}
                value.clear()
                value.update(items)
            elif isinstance(value, tuple):
                return tuple(replace(item) for item in value)
            elif isinstance(value, nx.MultiDiGraph):
                for name, item in vars(value).items():
                    object.__setattr__(value, name, replace(item))
            elif type(value).__module__ == __name__ and hasattr(value, "__dict__"):
                for name, item in vars(value).items():
                    if name != "systemic_space":
                        object.__setattr__(value, name, replace(item))
            return value

        replace(root)

    def prepare_entities(
        self,
        root: System | Component,
        entities: Sequence[Entity],
        target_space: SystemicSpace,
    ) -> None:
        for entity in entities:
            entity.systemic_space = target_space
            if isinstance(entity, SystemState):
                entity._history_recorders.clear()
            target_space.create(entity.identificator.id, entity)
        for system in (entity for entity in entities if isinstance(entity, System)):
            processes = tuple(system.processes.values())
            system.processes = ProcessManager(system)
            for process in processes:
                system.processes[process.identificator.id] = process
            system.SYSTEMIC_ATRIBUTES[Process] = system.processes

    def register(self, root: System | Component, target_space: SystemicSpace) -> None:
        for entity in self.reachable_entities(root):
            entity.systemic_space = target_space
            target_space.create(entity.identificator.id, entity)

class CategoryParameterResolver:

    def apply(
        self,
        root: System | Component,
        parameters: Mapping[str, Any],
    ) -> None:
        for parameter, value in parameters.items():
            path = parameter.split(".")
            target_name = path[-1]
            scope = ".".join(path[:-1])
            matches = self.find_targets(root, target_name, scope)
            if not matches:
                raise KeyError(f"No existe el parámetro '{parameter}' en la categoría.")
            if len(matches) > 1:
                raise ValueError(
                    f"El parámetro '{parameter}' es ambiguo; especifique su ruta."
                )
            matches[0](value)

    def find_targets(
        self,
        root: System | Component,
        target_name: str,
        scope: str,
    ) -> list[Callable[[Any], None]]:
        targets: list[tuple[set[str], Callable[[Any], None]]] = []

        if isinstance(root, Component):
            targets.extend(
                root.category_parameter_targets(target_name, "component")
            )
        else:
            targets.extend(root.category_parameter_targets(target_name))

        matching = [
            setter
            for scopes, setter in targets
            if not scope or any(
                scope == alias
                or scope.startswith(alias + ".")
                or alias.startswith(scope + ".")
                for alias in scopes
            )
        ]
        return matching

class CategoryCompositionValidator:

    @staticmethod
    def category_name(entity: Any) -> str:
        identification = getattr(entity, "identificator", None)
        return (
            getattr(entity, "name", None)
            or getattr(identification, "label", None)
            or type(entity).__name__
        )

    def validate_collection(
        self,
        expected: Mapping[Any, Any],
        actual: Mapping[Any, Any],
        path: str,
        constraints: Mapping[str, CategoryConstraint],
    ) -> None:
        constraint = constraints.get(path)
        if constraint is not None:
            constraint.validate(actual, path)
            return
        expected_signature = sorted(
            (type(item).__name__, self.category_name(item))
            for item in expected.values()
        )
        actual_signature = sorted(
            (type(item).__name__, self.category_name(item))
            for item in actual.values()
        )
        if expected_signature != actual_signature:
            raise ValueError(f"La composición de '{path}' no coincide con la categoría.")

    def validate(
        self,
        template: System | Component,
        instance: System | Component,
        constraints: Mapping[str, CategoryConstraint],
    ) -> None:
        if isinstance(template, Component) and isinstance(instance, Component):
            template.category_validate_instance(instance, constraints, self)
            return
        if isinstance(template, System) and isinstance(instance, System):
            template.category_validate_instance(instance, constraints, self)
            return

    def system_components(self, system: System) -> dict[UUID, Component]:
        components: dict[UUID, Component] = {}
        for structure in system.structures.values():
            components.update(structure.components)
        return components

    def validate_state(
        self,
        expected: SystemState,
        actual: SystemState,
        constraints: Mapping[str, CategoryConstraint],
    ) -> None:
        self.validate_collection(
            expected.elements,
            actual.elements,
            "state_elements",
            constraints,
        )
        actual_by_name = {
            element.name: element
            for element in actual.elements.values()
        }
        for expected_element in expected.elements.values():
            actual_element = actual_by_name.get(
                getattr(expected_element, "name", "")
            )
            if actual_element is None:
                continue
            if isinstance(expected_element, VariableElement) and isinstance(
                actual_element,
                VariableElement,
            ):
                if expected_element.constraints != actual_element.constraints:
                    raise ValueError(
                        f"Las restricciones de '{expected_element.name}' no coinciden con la categoría."
                    )
            elif isinstance(expected_element, DiscreteStateElement) and isinstance(
                actual_element,
                DiscreteStateElement,
            ):
                if expected_element.allowed_values != actual_element.allowed_values:
                    raise ValueError(
                        f"Los valores permitidos de '{expected_element.name}' no coinciden con la categoría."
                    )
            elif isinstance(expected_element, DependentExpressionElement) and isinstance(
                actual_element,
                DependentExpressionElement,
            ):
                if (
                    expected_element.expression != actual_element.expression
                    or expected_element.constraints != actual_element.constraints
                ):
                    raise ValueError(
                        f"La expresión '{expected_element.name}' no coincide con la categoría."
                    )
            elif isinstance(expected_element, FunctionElement) and isinstance(
                actual_element,
                FunctionElement,
            ):
                if (
                    expected_element.arguments != actual_element.arguments
                    or expected_element.expression != actual_element.expression
                ):
                    raise ValueError(
                        f"La función '{expected_element.name}' no coincide con la categoría."
                    )

    def validate_structure(
        self,
        expected: SystemStructure,
        actual: SystemStructure,
        constraints: Mapping[str, CategoryConstraint],
    ) -> None:
        if "structure_nodes" not in constraints:
            self.validate_collection(
                expected.nodes,
                actual.nodes,
                "structure_nodes",
                constraints,
            )
        if "structure_relations" not in constraints:
            self.validate_collection(
                expected.relations,
                actual.relations,
                "structure_relations",
                constraints,
            )
        if (
            "structure_nodes" not in constraints
            and "structure_relations" not in constraints
            and expected.category_topology_signature()
            != actual.category_topology_signature()
        ):
            raise ValueError("La topología de la estructura no coincide con la categoría.")

    def validate_processor(
        self,
        expected: SystemProcessor,
        actual: SystemProcessor,
        constraints: Mapping[str, CategoryConstraint],
    ) -> None:
        self.validate_collection(
            expected.ports,
            actual.ports,
            "processor_ports",
            constraints,
        )
        if (expected.system_state is None) != (actual.system_state is None):
            raise ValueError("El estado del processor no coincide con la categoría.")
        if expected.system_state is not None and actual.system_state is not None:
            self.validate_state(expected.system_state, actual.system_state, constraints)

    def validate_processes(
        self,
        expected: Mapping[Any, Process],
        actual: Mapping[Any, Process],
        constraints: Mapping[str, CategoryConstraint],
    ) -> None:
        self.validate_collection(expected, actual, "processes", constraints)
        unmatched = list(actual.values())
        for expected_process in expected.values():
            actual_process = next(
                (
                    process
                    for process in unmatched
                    if type(process) is type(expected_process)
                    and self.category_name(process) == self.category_name(expected_process)
                ),
                None,
            )
            if actual_process is None:
                continue
            unmatched.remove(actual_process)
            for attribute, rule_name in (
                ("trigger_ids", "process_triggers"),
                ("action_ids", "process_actions"),
            ):
                expected_members = {
                    identifier: expected_process.systemic_space.get(identifier)
                    for identifier in getattr(expected_process, attribute)
                }
                actual_members = {
                    identifier: actual_process.systemic_space.get(identifier)
                    for identifier in getattr(actual_process, attribute)
                }
                if any(member is None for member in expected_members.values()) or any(
                    member is None for member in actual_members.values()
                ):
                    raise ValueError(f"{rule_name} contiene una referencia inexistente.")
                self.validate_collection(
                    expected_members,
                    actual_members,
                    rule_name,
                    constraints,
                )
                expected_signature = tuple(
                    self.process_member_signature(member)
                    for member in expected_members.values()
                )
                actual_signature = tuple(
                    self.process_member_signature(member)
                    for member in actual_members.values()
                )
                if expected_signature != actual_signature:
                    raise ValueError(
                        f"La composición de '{rule_name}' no coincide con la categoría."
                    )

    def process_member_signature(self, member: Entity) -> tuple[Any, ...]:
        signature = []
        for name, value in vars(member).items():
            if name in ("systemic_space", "identificator"):
                continue
            if isinstance(value, UUID):
                reference = member.systemic_space.get(value)
                value = (
                    None
                    if reference is None
                    else (type(reference).__name__, self.category_name(reference))
                )
            elif isinstance(value, (tuple, list)) and all(
                isinstance(item, UUID) for item in value
            ):
                value = tuple(
                    None
                    if (reference := member.systemic_space.get(item)) is None
                    else (type(reference).__name__, self.category_name(reference))
                    for item in value
                )
            signature.append((name, value))
        return tuple(signature)

class SystemicCategory(Entity):

    """A snapshot-based System/Component blueprint with composition policies.

    Composition is exact by default. A ``constraints`` entry relaxes that
    collection into count, required-name, and allowed-type rules. Parameter
    paths target state variables (``state.name``), semantic properties
    (``semantic.name``), or a named component in a System
    (``components.label.state.name``).

    Constraint paths are ``structures``, ``states``, ``processors``,
    ``processes``, ``components``, ``state_elements``, ``semantic_properties``,
    ``processor_ports``, ``structure_nodes``, ``structure_relations``,
    ``process_triggers``, and ``process_actions``.
    """

    def __init__(self,
                 
        system_schema: System | Component | SystemicSpace,
        template: Optional[System | Component] = None,
        category_name: Optional[str] = None,
        *,
        systemic_space: Optional[SystemicSpace] = None,
        label: Optional[str] = None,
        constraints: Optional[Mapping[str, CategoryConstraint]] = None,
    ) -> None:

        if isinstance(system_schema, SystemicSpace):
            if template is None:
                raise TypeError(
                    "SystemicCategory requiere un System o Component como plantilla."
                )
            schema = template
            category_space = systemic_space or system_schema
        else:
            if template is not None:
                raise TypeError(
                    "No se debe proporcionar template cuando la plantilla es el primer argumento."
                )
            schema = system_schema
            if not isinstance(schema, (System, Component)):
                raise TypeError("La plantilla debe ser un System o Component.")
            category_space = systemic_space or schema.systemic_space
        if not isinstance(schema, (System, Component)):
            raise TypeError("La plantilla debe ser un System o Component.")
        if category_space is not schema.systemic_space:
            raise ValueError("La categoría y su plantilla deben compartir SystemicSpace.")

        super().__init__(systemic_space=category_space)
        self.identificator: Identification = Identification(
            entity=Ontology.EntityType.SYSTEM_CATEGORY,
            label=label or category_name,
        )
        self.space_auto_registry()
        self.system_schema: System | Component = deepcopy(
            schema,
            {id(schema.systemic_space): schema.systemic_space},
        )
        self.category_name = category_name or label or "Systemic category"
        self.constraints = dict(constraints or {})
        self.instance_builder = CategoryGraphBuilder()
        self.parameter_resolver = CategoryParameterResolver()
        self.composition_validator = CategoryCompositionValidator()

    def instantiate(
        self,
        systemic_space: Optional[SystemicSpace] = None,
        parameters: Optional[Mapping[str, Any]] = None,
    ) -> System | Component:
        target_space = systemic_space or self.systemic_space
        instance = self.instance_builder.clone(
            self.system_schema,
            SystemicSpace(),
        )
        self.parameter_resolver.apply(instance, parameters or {})
        self.validate(instance)
        self.instance_builder.register(instance, target_space)
        instance.category = self
        return instance

    def generate_instance(
        self,
        systemic_space: Optional[SystemicSpace] = None,
        parameters: Optional[Mapping[str, Any]] = None,
    ) -> System | Component:
        return self.instantiate(systemic_space, parameters)

    def validate(self, instance: System | Component) -> None:
        if not isinstance(instance, type(self.system_schema)):
            raise TypeError(
                f"La categoría requiere {type(self.system_schema).__name__}."
            )
        self.composition_validator.validate(
            self.system_schema,
            instance,
            self.constraints,
        )

    def _apply_parameters(
        self,
        instance: System | Component,
        parameters: Mapping[str, Any],
    ) -> None:
        self.parameter_resolver.apply(instance, parameters)

""" ATTRIBUTES AND SEMANTIC STATES"""

class SystemicAttribute:
    
    def __init__(
        self, 
        name : str,
        data : Any,
        ) -> None:

        if not name:
            raise ValueError("Cannot create an empty attribute")
        self.name : str = name
        self.data : Any = data
        self.type : Any = None

class SystemicProperty:
    def __init__(self, name: str, value: Any, value_type: Optional[type] = None) -> None:
        if not name or not name.strip():
            raise ValueError("SystemicProperty requiere un nombre no vacío.")
        self.name = name
        self.value = value
        self.value_type = value_type or type(value)

    def validate(self, value: Any) -> Any:
        if self.value_type is not Any and (
            not isinstance(value, self.value_type)
            or (self.value_type is int and isinstance(value, bool))
        ):
            raise TypeError(
                f"La propiedad '{self.name}' requiere valores de tipo "
                f"{self.value_type.__name__}."
            )
        return value

class SystemicSemanticState(Entity):
    
    def __init__(
        self,
        systemic_space : SystemicSpace ) -> None:

        super().__init__(systemic_space = systemic_space)
        self.identificator : Identification = Identification(entity = Ontology.EntityType.SEMANTIC_STATE)
        self.space_auto_registry()
        self.attributes : list[SystemicAttribute] = []
        self.properties: dict[str, SystemicProperty] = {}

    def add_property(self, property: SystemicProperty) -> None:
        if not isinstance(property, SystemicProperty):
            raise TypeError("Se requiere una instancia de SystemicProperty.")
        if property.name in self.properties:
            raise ValueError(f"La propiedad '{property.name}' ya existe.")
        self.properties[property.name] = property

    def set_value(self, name: str, value: Any) -> None:
        property = self.properties.get(name)
        if property is None:
            raise KeyError(f"No existe la propiedad semántica '{name}'.")
        property.value = property.validate(value)

    def category_parameter_targets(
        self,
        target_name: str,
        scope: str,
    ) -> list[tuple[set[str], Callable[[Any], None]]]:
        if target_name not in self.properties:
            return []
        return [(
            {
                scope,
                f"{scope}.semantic",
                f"{scope}.semantic_state",
                "semantic",
                "semantic_state",
            },
            lambda value, name=target_name: self.set_value(name, value),
        )]

    @property
    def access_state(self) -> dict[str, Any]:
        return {name: property.value for name, property in self.properties.items()}

    @property 
    def access_values(self) -> dict[str, Any]:
        attributes_dict : dict[str, Any] = {}
        for attribute in self.attributes:
            attributes_dict[attribute.name] = attribute.data
        attributes_dict.update(self.access_state)
        return attributes_dict

# =================================
# SYSTEMS STATE
# =================================

@dataclass(frozen=True)
class ValueConstraints:
    minimum: Optional[float] = None
    maximum: Optional[float] = None
    predicates: tuple[tuple[str, Callable[[float], bool]], ...] = ()

    def __post_init__(self) -> None:
        if (
            self.minimum is not None
            and self.maximum is not None
            and self.minimum > self.maximum
        ):
            raise ValueError("El límite mínimo no puede superar al máximo.")

    def validate(
        self,
        value: Union[float, np.ndarray],
        subject: str,
    ) -> Union[float, np.ndarray]:
        try:
            numeric_value = np.asarray(value, dtype=float)
        except (TypeError, ValueError) as error:
            raise ValueError(f"{subject} debe ser numérico.") from error

        if not np.all(np.isfinite(numeric_value)):
            raise ValueError(f"{subject} debe contener solo valores finitos.")
        if numeric_value.size == 0:
            raise ValueError(f"{subject} no puede estar vacío.")
        if self.minimum is not None and np.any(numeric_value < self.minimum):
            raise ValueError(f"{subject} no puede ser menor que {self.minimum}.")
        if self.maximum is not None and np.any(numeric_value > self.maximum):
            raise ValueError(f"{subject} no puede superar {self.maximum}.")

        for predicate_name, predicate in self.predicates:
            if not all(bool(predicate(float(item))) for item in numeric_value.flat):
                raise ValueError(
                    f"{subject} no cumple la restricción '{predicate_name}'."
                )

        if numeric_value.ndim == 0:
            return float(numeric_value)
        return numeric_value.copy()

class StateElement(Entity):

    def __init__(self, systemic_space : SystemicSpace) -> None:
        super().__init__(systemic_space = systemic_space)
        self.identificator : Identification = Identification(entity = Ontology.EntityType.ELEMENT)
        self._owner_state_id: Optional[UUID] = None
        self.space_auto_registry()

class VariableElement(StateElement):

    def __init__(self, systemic_space: SystemicSpace, name: str, initial_value: Optional[float] = None, 
        constraints: Optional[ValueConstraints] = None,) -> None:
        
        self.constraints = constraints if constraints is not None else ValueConstraints()
        validated_value = (
            None
            if initial_value is None
            else float(self.constraints.validate(initial_value, f"Variable '{name}'"))
        )
        super().__init__(systemic_space = systemic_space)
        self.name = name
        self.symbol : sym.Symbol = sym.Dummy(name = name)
        self._value: Optional[float] = validated_value

    @property
    def value(self) -> Optional[float]:
        raise AttributeError("Lee o modifica el valor mediante el SystemState propietario.")

DiscreteValue = Union[str, int, bool, Enum]
StateValue = Union[float, DiscreteValue]

class DiscreteStateElement(StateElement):
    def __init__(
        self,
        systemic_space: SystemicSpace,
        name: str,
        initial_value: Optional[DiscreteValue] = None,
        allowed_values: Optional[Sequence[DiscreteValue]] = None,
    ) -> None:
        if not name:
            raise ValueError("name no puede estar vacío.")
        values = None if allowed_values is None else tuple(allowed_values)
        if values is not None:
            if not values:
                raise ValueError("allowed_values no puede estar vacío.")
            if len(set(values)) != len(values):
                raise ValueError("allowed_values no puede contener duplicados.")
            for value in values:
                self._validate_type(value)
        super().__init__(systemic_space)
        self.name = name
        self.allowed_values = values
        self._value = (
            None if initial_value is None else self.validate_value(initial_value)
        )

    @staticmethod
    def _validate_type(value: Any) -> None:
        if not isinstance(value, (str, int, bool, Enum)):
            raise TypeError("Un valor discreto debe ser str, int, bool o Enum.")

    def validate_value(self, value: DiscreteValue) -> DiscreteValue:
        self._validate_type(value)
        if self.allowed_values is not None and value not in self.allowed_values:
            raise ValueError(f"El valor discreto '{value}' no está permitido.")
        return value

class DependentExpressionElement(StateElement):

    def __init__(self, systemic_space: SystemicSpace, name: str, expression: sym.Expr, constraints: Optional[ValueConstraints] = None,) -> None:
        
        super().__init__(systemic_space = systemic_space)
        self.name : str = name
        self.symbol : sym.Symbol = sym.Dummy(name = name)
        self.expression : sym.Expr = expression
        self.constraints = constraints if constraints is not None else ValueConstraints()

class FunctionElement(StateElement):

    def __init__(self, systemic_space: SystemicSpace, name: str, arguments: Sequence[sym.Symbol], expression: sym.Expr,
                 ) -> None:
        if not name:
            raise ValueError("FunctionElement requiere un nombre no vacío.")
        if not isinstance(expression, sym.Expr):
            raise TypeError("expression debe ser una expresión simbólica de SymPy.")
        function_arguments = tuple(arguments)
        if not function_arguments:
            raise ValueError("FunctionElement requiere al menos un argumento.")
        if any(not isinstance(argument, sym.Symbol) for argument in function_arguments):
            raise TypeError("Cada argumento de la función debe ser un símbolo de SymPy.")
        if len(set(function_arguments)) != len(function_arguments):
            raise ValueError("Los argumentos de la función deben ser únicos.")
        unbound_symbols = expression.free_symbols - set(function_arguments)
        if unbound_symbols:
            names = ", ".join(sorted(str(symbol) for symbol in unbound_symbols))
            raise ValueError(
                f"La función contiene símbolos que no son argumentos: {names}."
            )

        super().__init__(systemic_space=systemic_space)
        self.identificator.entity = Ontology.EntityType.FUNCTION_ELEMENT
        self.identificator.label = name
        self.name = name
        self.arguments = function_arguments
        self.expression = expression
        self.function = sym.Lambda(self.arguments, self.expression)
        self._compiled_function = sym.lambdify(
            self.arguments,
            self.expression,
            modules=["numpy", "scipy"],
        )
        self.space_auto_registry()

    def evaluate(self, *arguments: float | complex | np.ndarray) -> float | complex | np.ndarray:
        if len(arguments) != len(self.arguments):
            raise ValueError(
                f"La función '{self.name}' requiere {len(self.arguments)} argumentos."
            )
        numeric_arguments = []
        for argument in arguments:
            value = np.asarray(argument)
            if not np.issubdtype(value.dtype, np.number):
                raise TypeError("Los argumentos de la función deben ser numéricos.")
            if not np.all(np.isfinite(value)):
                raise ValueError("Los argumentos de la función deben ser finitos.")
            numeric_arguments.append(value.item() if value.ndim == 0 else value)

        result = np.asarray(self._compiled_function(*numeric_arguments))
        if not np.issubdtype(result.dtype, np.number):
            raise TypeError("La función debe producir un resultado numérico.")
        if not np.all(np.isfinite(result)):
            raise ValueError("La función produjo resultados no finitos.")
        if result.ndim == 0:
            return result.item()
        return result.copy()

class CompiledStateKernel:

    def __init__(self, input_symbols: list[sym.Symbol], target_symbols: list[sym.Symbol], compiled_symbols: list[sym.Symbol], compiled_function: Callable, 
    output_constraints: dict[sym.Symbol, ValueConstraints],):
        
        self.input_symbols: list[sym.Symbol] = input_symbols
        self.target_symbols: list[sym.Symbol] = target_symbols
        self.compiled_symbols: list[sym.Symbol] = compiled_symbols
        self._execute_num: Callable = compiled_function
        self._output_constraints = output_constraints

    def evaluate_to_dict(self, *args) -> dict[sym.Symbol, np.ndarray]:
        try:
            with np.errstate(invalid="raise", divide="raise", over="raise"):
                raw_outputs = self._execute_num(*args)
        except (ArithmeticError, ValueError, FloatingPointError) as error:
            raise ValueError(
                "La evaluación encontró un valor fuera del dominio numérico."
            ) from error
        evaluated: dict[sym.Symbol, Any] = {}
        if len(self.compiled_symbols) == 1:
            array = np.asarray(raw_outputs)
            while array.ndim > 1 and array.shape[0] == 1:
                array = array[0]
            scalar_input = all(
                np.asarray(argument).ndim == 0
                for argument in args
            )
            if scalar_input and array.size == 1:
                evaluated[self.compiled_symbols[0]] = np.asarray(array.item())
            else:
                evaluated[self.compiled_symbols[0]] = array
        else:
            try:
                output_count = len(raw_outputs)
            except TypeError as error:
                raise RuntimeError(
                    "El kernel compilado devolvió una cantidad inesperada de resultados."
                ) from error
            if output_count != len(self.compiled_symbols):
                raise RuntimeError(
                    "El kernel compilado devolvió una cantidad inesperada de resultados."
                )
            evaluated = {
                symbol: np.asarray(result)
                for symbol, result in zip(self.compiled_symbols, raw_outputs)
            }
        for symbol, constraints in self._output_constraints.items():
            constraints.validate(evaluated[symbol], f"Resultado '{symbol.name}'")
        return {symbol: evaluated[symbol] for symbol in self.target_symbols}

class SystemState(Entity):

    def __init__(self, systemic_space : SystemicSpace) -> None:
        super().__init__(systemic_space = systemic_space)
        self.identificator : Identification = Identification(entity = Ontology.EntityType.SYSTEM_STATE)
        self.space_auto_registry()

        self.elements : dict[UUID, StateElement] = {}
        self._variables_by_name : dict[str, VariableElement] = {}
        self._discrete_variables_by_name: dict[str, DiscreteStateElement] = {}
        self._expressions_by_symbol : dict[sym.Symbol, sym.Expr] = {}

        self.expressions : list[DependentExpressionElement] = []
        self.symbols : list[sym.Symbol] = []
        self._active_kernel: Optional[CompiledStateKernel] = None
        self._history_recorders: list[
            tuple[TemporalHistory, Callable[[], float]]
        ] = []

    def add_element(self, element : UUID) -> None:
        entity_element = self.systemic_space.get(element)

        if not isinstance(entity_element, StateElement):
            raise KeyError(f"El ID {element} no corresponde a un elemento de estado.")
        if entity_element._owner_state_id not in (None, self.identificator.id):
            raise ValueError("El elemento ya pertenece a otro SystemState.")

        if isinstance(entity_element, VariableElement):
            existing_variable = self._variables_by_name.get(entity_element.name)
            if existing_variable is not None and existing_variable is not entity_element:
                raise ValueError(f"Ya existe una variable llamada '{entity_element.name}' en este estado.")
            if entity_element.name in self._discrete_variables_by_name:
                raise ValueError(f"Ya existe un elemento llamado '{entity_element.name}' en este estado.")
        if isinstance(entity_element, DiscreteStateElement):
            existing_discrete = self._discrete_variables_by_name.get(
                entity_element.name
            )
            if existing_discrete is not None and existing_discrete is not entity_element:
                raise ValueError(f"Ya existe un elemento llamado '{entity_element.name}' en este estado.")
            if entity_element.name in self._variables_by_name:
                raise ValueError(f"Ya existe una variable llamada '{entity_element.name}' en este estado.")

        entity_element._owner_state_id = self.identificator.id
        self.elements[element] = entity_element
        if isinstance(entity_element, VariableElement):
            self._variables_by_name[entity_element.name] = entity_element
            self._active_kernel = None

        elif isinstance(entity_element, DiscreteStateElement):
            self._discrete_variables_by_name[entity_element.name] = entity_element

        elif isinstance(entity_element, DependentExpressionElement):
            if entity_element not in self.expressions:
                self.expressions.append(entity_element)
            self._expressions_by_symbol[entity_element.symbol] = entity_element.expression
            self._active_kernel = None

    def category_parameter_targets(
        self,
        target_name: str,
        scope: str,
    ) -> list[tuple[set[str], Callable[[Any], None]]]:
        targets: list[tuple[set[str], Callable[[Any], None]]] = []
        for element_id, element in self.elements.items():
            if getattr(element, "name", None) != target_name:
                continue
            aliases = {
                scope,
                f"{scope}.elements",
                "state",
                "states",
            }
            if isinstance(element, VariableElement):
                targets.append((
                    aliases,
                    lambda value, item_id=element_id:
                        self.set_value(item_id, value),
                ))
            elif isinstance(element, DiscreteStateElement):
                targets.append((
                    aliases,
                    lambda value, item_id=element_id:
                        self.set_discrete_value(item_id, value),
                ))
        return targets

    def read_value(self, element: UUID) -> float:
        entity_element = self.elements.get(element)
        if not isinstance(entity_element, VariableElement):
            raise KeyError("Solo se puede leer una variable que pertenezca a este estado.")
        if entity_element._value is None:
            raise ValueError(f"La variable '{entity_element.name}' no tiene valor asignado.")
        return float(
            entity_element.constraints.validate(
                entity_element._value,
                f"Variable '{entity_element.name}'",
            )
        )

    def read_discrete_value(self, element: UUID) -> DiscreteValue:
        entity_element = self.elements.get(element)
        if not isinstance(entity_element, DiscreteStateElement):
            raise KeyError(
                "Solo se puede leer un DiscreteStateElement de este estado."
            )
        if entity_element._value is None:
            raise ValueError(
                f"El elemento discreto '{entity_element.name}' no tiene valor asignado."
            )
        return entity_element.validate_value(entity_element._value)

    def set_discrete_value(self, element: UUID, value: DiscreteValue) -> None:
        entity_element = self.elements.get(element)
        if not isinstance(entity_element, DiscreteStateElement):
            raise KeyError(
                "Solo se puede asignar valor a un DiscreteStateElement de este estado."
            )
        validated_value = entity_element.validate_value(value)
        self._commit_state_updates({element: validated_value})

    def read_element(
        self,
        element: UUID,
    ) -> Union[float, np.ndarray, sym.Lambda, DiscreteValue]:
        entity_element = self.elements.get(element)
        if isinstance(entity_element, VariableElement):
            return self.read_value(element)
        if isinstance(entity_element, DiscreteStateElement):
            return self.read_discrete_value(element)
        if isinstance(entity_element, DependentExpressionElement):
            kernel = self._active_kernel
            if kernel is None or entity_element.symbol not in kernel.target_symbols:
                raise RuntimeError(
                    f"La expresión '{entity_element.name}' debe incluirse en "
                    "compile_state() antes de consultarla."
                )
            return self.evaluate()[entity_element.symbol].copy()
        if isinstance(entity_element, FunctionElement):
            return entity_element.function
        raise KeyError("El elemento no es una variable o expresión de este estado.")

    def evaluate_function(
        self,
        element: UUID,
        *arguments: float | complex | np.ndarray,
    ) -> float | complex | np.ndarray:
        entity_element = self.elements.get(element)
        if not isinstance(entity_element, FunctionElement):
            raise KeyError("El elemento solicitado no es una función de este estado.")
        return entity_element.evaluate(*arguments)

    def set_value(self, element: UUID, value: float) -> None:
        self.set_values({element: value})

    def validate_values(self, updates: dict[UUID, float]) -> dict[UUID, float]:
        validated_updates: dict[UUID, float] = {}
        candidate_values: dict[str, float] = {}
        for element, value in updates.items():
            entity_element = self.elements.get(element)
            if not isinstance(entity_element, VariableElement):
                raise KeyError("Solo se puede asignar valor a variables de este estado.")
            validated_value = entity_element.constraints.validate(
                value,
                f"Variable '{entity_element.name}'",
            )
            if not isinstance(validated_value, float):
                raise TypeError(
                    "Una VariableElement solo puede almacenar un valor escalar."
                )
            validated_updates[element] = validated_value
            candidate_values[entity_element.name] = validated_value

        if (
            self._active_kernel is not None
            and all(
                variable._value is not None or variable.name in candidate_values
                for variable in self._variables_by_name.values()
            )
        ):
            self.evaluate(custom_values = candidate_values)
        return validated_updates

    def validate_state_updates(
        self,
        updates: Mapping[UUID, StateValue],
    ) -> dict[UUID, StateValue]:
        numeric_updates: dict[UUID, float] = {}
        discrete_updates: dict[UUID, DiscreteValue] = {}
        for element_id, value in updates.items():
            element = self.elements.get(element_id)
            if isinstance(element, VariableElement):
                if isinstance(value, (str, bool, Enum)) or not isinstance(
                    value, (int, float, np.number)
                ):
                    raise TypeError("Una VariableElement requiere un valor numérico.")
                numeric_updates[element_id] = float(value)
            elif isinstance(element, DiscreteStateElement):
                if not isinstance(value, (str, int, bool, Enum)):
                    raise TypeError(
                        "Un DiscreteStateElement requiere un valor categórico."
                    )
                discrete_updates[element_id] = value
            else:
                raise KeyError(
                    "Cada elemento debe pertenecer al estado y ser asignable."
                )
        validated: dict[UUID, StateValue] = dict(self.validate_values(numeric_updates))
        for element_id, value in discrete_updates.items():
            element = self.elements[element_id]
            if not isinstance(element, DiscreteStateElement):
                raise TypeError("El elemento discreto dejó de pertenecer al estado.")
            validated[element_id] = element.validate_value(value)
        return validated

    def set_values(self, updates: dict[UUID, float]) -> None:
        validated_updates = self.validate_values(updates)
        self._commit_validated_values(validated_updates)

    def _commit_state_updates(
        self,
        updates: Mapping[UUID, StateValue],
        record_history: bool = True,
    ) -> None:
        validated_updates = self.validate_state_updates(updates)
        discrete_updates: dict[UUID, DiscreteValue] = {}
        numeric_updates: dict[UUID, float] = {}
        for element_id, value in validated_updates.items():
            element = self.elements[element_id]
            if isinstance(element, VariableElement):
                if not isinstance(value, float):
                    raise TypeError("Una VariableElement requiere un valor numérico.")
                numeric_updates[element_id] = value
            elif isinstance(element, DiscreteStateElement):
                if not isinstance(value, (str, int, bool, Enum)):
                    raise TypeError("Un DiscreteStateElement requiere un valor categórico.")
                discrete_updates[element_id] = value
            else:
                raise TypeError("El elemento no es una variable asignable.")
        self._commit_validated_values(numeric_updates, record_history=False)
        for element_id, value in discrete_updates.items():
            element = self.elements[element_id]
            if not isinstance(element, DiscreteStateElement):
                raise TypeError("El elemento discreto dejó de pertenecer al estado.")
            element._value = value
        if record_history:
            for history, time_provider in tuple(self._history_recorders):
                now = time_provider()
                for element_id, value in discrete_updates.items():
                    history.record_discrete(
                        self.identificator.id,
                        element_id,
                        value,
                        now,
                    )
                history.record_state(self, now)

    def _commit_validated_values(
        self,
        updates: dict[UUID, float],
        record_history: bool = True,
    ) -> None:
        for element, value in updates.items():
            variable = self.elements[element]
            if not isinstance(variable, VariableElement):
                raise TypeError("La variable validada dejó de pertenecer al estado.")
            variable._value = value
        if record_history:
            for history, time_provider in tuple(self._history_recorders):
                history.record_state(self, time_provider())

    def compile_state(self, targets: dict[sym.Symbol, sym.Expr], custom_mappings: Optional[dict[str, Callable[..., Any]]] = None) -> CompiledStateKernel:
        """
        Compila el mapa de expresiones algebraicas. Admite un diccionario 'custom_mappings'
        para enlazar funciones u operadores avanzados de NumPy/SciPy que SymPy deba traducir.
        """
        self.symbols = [var.symbol for var in self._variables_by_name.values()]
        substitutions = {sym_key: expr_val for sym_key, expr_val in self._expressions_by_symbol.items()}
        expanded_substitutions: dict[sym.Symbol, sym.Expr] = {}

        def resolve_expression(symbol: sym.Symbol, resolving: set[sym.Symbol]) -> sym.Expr:
            if symbol in expanded_substitutions:
                return expanded_substitutions[symbol]
            if symbol in resolving:
                raise ValueError(f"Dependencia circular detectada en la expresión '{symbol}'.")

            expression = substitutions[symbol]
            dependencies = {
                dependency: resolve_expression(dependency, resolving | {symbol})
                for dependency in expression.free_symbols
                if isinstance(dependency, sym.Symbol) and dependency in substitutions
            }
            resolved_expression = expression.xreplace(dependencies)
            expanded_substitutions[symbol] = resolved_expression
            return resolved_expression

        for symbol in substitutions:
            resolve_expression(symbol, set())
        
        if not targets:
            raise ValueError("Se requiere al menos un objetivo para compilar el estado.")

        target_symbols = list(targets.keys())
        raw_expressions = list(targets.values())
        flat_expressions = [expr.xreplace(expanded_substitutions) for expr in raw_expressions]

        variables_by_symbol = {
            variable.symbol: variable for variable in self._variables_by_name.values()
        }
        expressions_by_symbol = {
            expression.symbol: expression for expression in self.expressions
        }
        owned_symbols = set(variables_by_symbol) | set(expressions_by_symbol)
        owned_variable_symbols = set(variables_by_symbol)
        expressions_to_validate = dict(expanded_substitutions)
        for target_symbol, expression in zip(target_symbols, flat_expressions):
            if target_symbol not in owned_symbols:
                raise ValueError(
                    f"El objetivo '{target_symbol}' no pertenece a este SystemState."
                )
            if target_symbol in expressions_by_symbol:
                expressions_to_validate[target_symbol] = expression

        for expression_symbol, expression in expressions_to_validate.items():
            foreign_symbols = expression.free_symbols - owned_variable_symbols
            if foreign_symbols:
                names = ", ".join(sorted(str(symbol) for symbol in foreign_symbols))
                raise ValueError(
                    f"La expresión '{expression_symbol}' depende de símbolos ajenos "
                    f"al estado: {names}. Usa StateTransducer para consultarlos."
                )

        compiled_symbols = list(target_symbols)
        compiled_expressions = list(flat_expressions)
        output_constraints: dict[sym.Symbol, ValueConstraints] = {}
        for symbol in target_symbols:
            target_element = expressions_by_symbol.get(symbol)
            if target_element is None:
                target_element = variables_by_symbol[symbol]
            output_constraints[symbol] = target_element.constraints

        for expression_symbol, expression in expressions_to_validate.items():
            if expression_symbol not in output_constraints:
                compiled_symbols.append(expression_symbol)
                compiled_expressions.append(expression)
                output_constraints[expression_symbol] = (
                    expressions_by_symbol[expression_symbol].constraints
                )

        # EXTENSIÓN: Construcción dinámica de la cadena de traducción de backend
        # Inyecta diccionarios de usuario sobre los backends estándar de cómputo científico

        compile_modules: list[Union[str, dict[str, Callable[..., Any]]]] = ['numpy', 'scipy']

        if custom_mappings: compile_modules.insert(0, custom_mappings)
        compiled_fn = sym.lambdify(
            args=self.symbols,
            expr=compiled_expressions,
            modules=compile_modules,
        )
        self._active_kernel = CompiledStateKernel(input_symbols=self.symbols, target_symbols=target_symbols, compiled_symbols=compiled_symbols, 
        compiled_function=compiled_fn, output_constraints=output_constraints,)

        return self._active_kernel

    def evaluate(self, custom_values: Optional[dict[str, Union[float, np.ndarray]]] = None) -> dict[sym.Symbol, np.ndarray]:
        if self._active_kernel is None:
            raise RuntimeError("Operación Inválida: Se debe invocar 'compile_state()' antes de evaluar el sistema.")

        custom_values = custom_values or {}
        unknown_names = custom_values.keys() - self._variables_by_name.keys()
        if unknown_names:
            names = ", ".join(sorted(unknown_names))
            raise KeyError(
                f"Las variables {names} no pertenecen a este estado. "
                "Usa StateTransducer para consultarlas."
            )

        input_args = []
        
        for sym_in in self.symbols:
            name = sym_in.name
            variable = self._variables_by_name[name]
            if name in custom_values:
                value = custom_values[name]
            else:
                if variable._value is None:
                    raise ValueError(f"Falta de Datos: La variable '{name}' no posee un valor asignado.")
                value = variable._value
            input_args.append(
                variable.constraints.validate(value, f"Variable '{name}'")
            )

        return self._active_kernel.evaluate_to_dict(*input_args)

    # EXTENSIÓN: Gestión de memoria y persistencia del Estado (Consolidación Temporal)
    def update_state_values(self, evaluation_results: dict[sym.Symbol, np.ndarray]) -> None:
        """
        Toma los mapas numéricos devueltos por .evaluate() y los escribe de regreso
        en las VariableElement independientes del sistema, actualizando su memoria histórica.
        """
        variables_by_symbol = {
            variable.symbol: variable for variable in self._variables_by_name.values()
        }
        updates: dict[VariableElement, float] = {}
        for sym_target, num_value in evaluation_results.items():
            variable = variables_by_symbol.get(sym_target)
            if variable is None:
                if sym_target in self._expressions_by_symbol:
                    continue
                raise KeyError(
                    f"El resultado '{sym_target}' no pertenece a este SystemState."
                )
            # For vector simulations, persist the last continuous state.
            value = float(num_value[-1]) if num_value.ndim > 0 else float(num_value)
            validated_value = variable.constraints.validate(
                value,
                f"Variable '{variable.name}'",
            )
            if not isinstance(validated_value, float):
                raise TypeError("Una VariableElement solo puede almacenar un valor escalar.")
            updates[variable] = validated_value

        candidate_values = {
            variable.name: value for variable, value in updates.items()
        }
        if (
            self._active_kernel is not None
            and all(
                variable._value is not None or variable in updates
                for variable in self._variables_by_name.values()
            )
        ):
            self.evaluate(custom_values = candidate_values)
        for variable, value in updates.items():
            variable._value = value

# =============================
# SYSTEMS PROCESSES
# =============================

"SYSTEMS TIME MANAGEMENT"

@dataclass(frozen=True)
class TrajectorySample:

    simulation_time: float
    state_id: UUID
    values: Mapping[UUID, Union[float, DiscreteValue]]

@dataclass(frozen=True)
class DiscreteStateEvent:

    simulation_time: float
    state_id: UUID
    element_id: UUID
    value: Union[str, int, bool, Enum]

class TemporalHistory:
    """In-memory numeric trajectories and explicitly recorded discrete changes."""

    def __init__(self) -> None:
        self.samples: list[TrajectorySample] = []
        self.discrete_events: list[DiscreteStateEvent] = []
        self._attached_states: set[UUID] = set()

    def attach_state(
        self,
        state: SystemState,
        time_provider: Callable[[], float],
    ) -> None:
        if not isinstance(state, SystemState):
            raise TypeError("state debe ser SystemState.")
        if not callable(time_provider):
            raise TypeError("time_provider debe ser invocable.")
        if state.identificator.id in self._attached_states:
            return
        state._history_recorders.append((self, time_provider))
        self._attached_states.add(state.identificator.id)
        self.record_state(state, time_provider())

    def record_state(
        self,
        state: SystemState,
        simulation_time: float,
    ) -> TrajectorySample:
        values: dict[UUID, Union[float, DiscreteValue]] = {
            element_id: float(element._value)
            for element_id, element in state.elements.items()
            if isinstance(element, VariableElement) and element._value is not None
        }
        values.update(
            {
                element_id: element._value
                for element_id, element in state.elements.items()
                if isinstance(element, DiscreteStateElement)
                and element._value is not None
            }
        )
        return self.record_values(state.identificator.id, simulation_time, values)

    def record_values(
        self,
        state_id: UUID,
        simulation_time: float,
        values: Mapping[UUID, Union[float, DiscreteValue]],
    ) -> TrajectorySample:
        time_value = float(simulation_time)
        if not isfinite(time_value):
            raise ValueError("simulation_time debe ser finito.")
        validated_values: dict[UUID, Union[float, DiscreteValue]] = {}
        for element_id, value in values.items():
            if isinstance(value, (str, bool, Enum)):
                validated_values[element_id] = value
            elif isinstance(value, int):
                validated_values[element_id] = value
            else:
                numeric_value = float(value)
                if not isfinite(numeric_value):
                    raise ValueError("Los valores de trayectoria deben ser finitos.")
                validated_values[element_id] = numeric_value
        sample = TrajectorySample(time_value, state_id, validated_values)
        self.samples.append(sample)
        return sample

    def record_discrete(
        self,
        state_id: UUID,
        element_id: UUID,
        value: DiscreteValue,
        simulation_time: float,
    ) -> DiscreteStateEvent:
        DiscreteStateElement._validate_type(value)
        time_value = float(simulation_time)
        if not isfinite(time_value):
            raise ValueError("simulation_time debe ser finito.")
        event = DiscreteStateEvent(time_value, state_id, element_id, value)
        self.discrete_events.append(event)
        return event

    def trajectory(self, state_id: UUID, element_id: UUID) -> ODETrajectory:
        samples = [
            (sample.simulation_time, sample.values[element_id])
            for sample in self.samples
            if sample.state_id == state_id and element_id in sample.values
        ]
        if not samples:
            raise KeyError("No hay muestras para el estado y elemento indicados.")
        if any(
            isinstance(value, (bool, Enum))
            or not isinstance(value, (int, float))
            for _, value in samples
        ):
            raise TypeError("La trayectoria solicitada no es numérica.")
        times = np.asarray([time_value for time_value, _ in samples], dtype=float)
        values = np.asarray([value for _, value in samples], dtype=float)
        return ODETrajectory(times, {element_id: values})

@dataclass(frozen=True)
class SimulationClock:
    """Maps simulation seconds to an aware calendar origin."""

    origin: datetime

    def __post_init__(self) -> None:
        if not isinstance(self.origin, datetime):
            raise TypeError("origin debe ser datetime.")
        if self.origin.tzinfo is None or self.origin.utcoffset() is None:
            raise ValueError("origin debe incluir una zona horaria.")
        round_trip = self.origin.astimezone(timezone.utc).astimezone(
            self.origin.tzinfo
        )
        if round_trip.replace(tzinfo=None) != self.origin.replace(tzinfo=None):
            raise ValueError("origin representa una hora local inexistente.")

    def to_datetime(self, simulation_time: float) -> datetime:
        time_value = float(simulation_time)
        if not isfinite(time_value):
            raise ValueError("simulation_time debe ser finito.")
        instant = self.origin.astimezone(timezone.utc) + timedelta(
            seconds=time_value
        )
        return instant.astimezone(self.origin.tzinfo)

    def to_simulation_time(self, instant: datetime) -> float:
        if not isinstance(instant, datetime):
            raise TypeError("instant debe ser datetime.")
        if instant.tzinfo is None or instant.utcoffset() is None:
            raise ValueError("instant debe incluir una zona horaria.")
        round_trip = instant.astimezone(timezone.utc).astimezone(instant.tzinfo)
        if round_trip.replace(tzinfo=None) != instant.replace(tzinfo=None):
            raise ValueError("instant representa una hora local inexistente.")
        return (
            instant.astimezone(timezone.utc)
            - self.origin.astimezone(timezone.utc)
        ).total_seconds()

@dataclass(frozen=True)
class ODETrajectory:

    times: np.ndarray
    values: dict[UUID, np.ndarray]

class ODEIntegrator:
    """Integrate variables across states; derivative-vector order follows variable_ids."""

    def __init__(
        self,
        state: Union[SystemState, Sequence[SystemState]],
        variable_ids: Sequence[UUID],
        derivatives: Callable[
            [float, np.ndarray],
            Union[Sequence[float], np.ndarray],
        ],
    ) -> None:
        states = (state,) if isinstance(state, SystemState) else tuple(state)
        if not states or any(not isinstance(candidate, SystemState) for candidate in states):
            raise TypeError("state debe ser SystemState o una secuencia no vacía de estados.")
        if len({candidate.identificator.id for candidate in states}) != len(states):
            raise ValueError("La secuencia de estados no puede contener duplicados.")
        if any(
            candidate.systemic_space is not states[0].systemic_space
            for candidate in states
        ):
            raise ValueError("Los estados ODE deben pertenecer al mismo SystemicSpace.")
        variables = tuple(variable_ids)
        if not variables or len(set(variables)) != len(variables):
            raise ValueError("variable_ids debe contener variables únicas y no vacías.")
        if not callable(derivatives):
            raise TypeError("derivatives debe ser invocable.")
        state_by_element = {
            element_id: candidate
            for candidate in states
            for element_id in candidate.elements
        }
        for element_id in variables:
            owner = state_by_element.get(element_id)
            if owner is None or not isinstance(owner.elements.get(element_id), VariableElement):
                raise KeyError("Cada variable debe pertenecer a uno de los estados indicados.")
        self.states = states
        self.state = states[0]
        self._state_by_element = state_by_element
        self.variable_ids = variables
        self.derivatives = derivatives

    def integrate(
        self,
        t_span: tuple[float, float],
        t_eval: Optional[Sequence[float]] = None,
        method: str = "RK45",
        rtol: float = 1e-3,
        atol: float = 1e-6,
        commit: bool = True,
    ) -> ODETrajectory:
        """Integrate over seconds and commit only after the whole path validates."""
        if len(t_span) != 2:
            raise ValueError("t_span debe contener inicio y fin.")
        start, end = (float(value) for value in t_span)
        if not isfinite(start) or not isfinite(end) or end <= start:
            raise ValueError("t_span requiere tiempos finitos con inicio < fin.")
        if not isfinite(rtol) or rtol <= 0 or not isfinite(atol) or atol <= 0:
            raise ValueError("rtol y atol deben ser finitos y positivos.")
        evaluation_times = None if t_eval is None else np.asarray(t_eval, dtype=float)
        if evaluation_times is not None and (
            evaluation_times.ndim != 1
            or len(evaluation_times) == 0
            or not np.all(np.isfinite(evaluation_times))
            or np.any(evaluation_times < start)
            or np.any(evaluation_times > end)
            or np.any(np.diff(evaluation_times) <= 0)
        ):
            raise ValueError("t_eval debe ser una secuencia creciente dentro de t_span.")
        if (
            commit
            and evaluation_times is not None
            and evaluation_times[-1] < end
        ):
            evaluation_times = np.append(evaluation_times, end)

        initial_values = np.asarray(
            [
                self._state_by_element[element_id].read_value(element_id)
                for element_id in self.variable_ids
            ],
            dtype=float,
        )

        def evaluate_derivatives(time_value: float, values: np.ndarray) -> np.ndarray:
            result = np.asarray(self.derivatives(time_value, values.copy()), dtype=float)
            if result.shape != initial_values.shape:
                raise ValueError("derivatives debe devolver un valor por variable.")
            if not np.all(np.isfinite(result)):
                raise ValueError("derivatives produjo valores no finitos.")
            return result

        result = sci.integrate.solve_ivp(
            evaluate_derivatives,
            (start, end),
            initial_values,
            method=method,
            t_eval=evaluation_times,
            rtol=rtol,
            atol=atol,
        )
        if not result.success:
            raise RuntimeError(f"La integración ODE falló: {result.message}")
        values_by_id = {
            element_id: np.asarray(result.y[index], dtype=float).copy()
            for index, element_id in enumerate(self.variable_ids)
        }
        for element_id, values in values_by_id.items():
            variable = self._state_by_element[element_id].elements[element_id]
            if not isinstance(variable, VariableElement):
                raise TypeError("Una variable ODE dejó de pertenecer al estado.")
            variable.constraints.validate(values, f"Trayectoria '{variable.name}'")

        if commit:
            updates_by_state: dict[SystemState, dict[UUID, float]] = {}
            for element_id, values in values_by_id.items():
                updates_by_state.setdefault(
                    self._state_by_element[element_id],
                    {},
                )[element_id] = float(values[-1])
            validated_by_state = {
                state: state.validate_values(updates)
                for state, updates in updates_by_state.items()
            }
            for state, updates in validated_by_state.items():
                state._commit_validated_values(updates, record_history=False)
            for state in self.states:
                state_values = {
                    element_id: float(element._value)
                    for element_id, element in state.elements.items()
                    if isinstance(element, VariableElement)
                    and element._value is not None
                }
                for history, _ in tuple(state._history_recorders):
                    for index, time_value in enumerate(result.t):
                        sample_values = dict(state_values)
                        sample_values.update(
                            {
                                element_id: float(values[index])
                                for element_id, values in values_by_id.items()
                                if self._state_by_element[element_id] is state
                            }
                        )
                        history.record_values(
                            state.identificator.id,
                            float(time_value),
                            sample_values,
                        )

        return ODETrajectory(np.asarray(result.t, dtype=float).copy(), values_by_id)

class StateTransducer:
    """Bridge between two states with explicitly granted variable write access."""

    def __init__(self, consumer: SystemState, provider: SystemState, writable_elements: Optional[set[UUID]] = None,) -> None:
        
        if consumer is provider:
            raise ValueError("StateTransducer requiere dos SystemState distintos.")
        
        self._consumer = consumer
        self._provider = provider
        self._writable_elements = frozenset(writable_elements or ())
        for element_id in self._writable_elements:
            if not isinstance(provider.elements.get(element_id), VariableElement):
                raise ValueError(
                    "Los permisos de escritura solo pueden asignarse a variables "
                    "del estado proveedor."
                )

    def read(self, element: UUID) -> Union[float, np.ndarray, sym.Lambda]:
        entity_element = self._provider.elements.get(element)
        if entity_element is None:
            raise KeyError("El elemento solicitado no pertenece al estado proveedor.")

        if isinstance(entity_element, VariableElement):
            return self._provider.read_value(element)

        if isinstance(entity_element, FunctionElement):
            return entity_element.function

        if isinstance(entity_element, DependentExpressionElement):
            kernel = self._provider._active_kernel
            if kernel is None or entity_element.symbol not in kernel.target_symbols:
                raise RuntimeError(
                    f"La expresión '{entity_element.name}' debe incluirse en "
                    "compile_state() del estado proveedor antes de consultarla."
                )
            return self._provider.evaluate()[entity_element.symbol].copy()

        raise TypeError("El tipo de elemento solicitado no se puede leer.")

    def write(self, element: UUID, value: float) -> None:
        if element not in self._writable_elements:
            raise PermissionError(
                "El puente no tiene permiso de escritura para esta variable."
            )
        self._provider.set_value(element, value)

"""SYSTEMS PROCESSES DECLARATION"""

@dataclass
class TokenProcessingResult:
    token_updates: dict[UUID, float] = field(default_factory=dict)
    processor_updates: dict[UUID, float] = field(default_factory=dict)

class ProcessTriggerKind(Enum):

    MANUAL = auto()
    TOKEN_RECEIVED = auto()
    CONDITION = auto()
    INTERVAL = auto()
    CALENDAR = auto()

class ProcessValueScope(Enum):


    SYSTEM_STATE = auto()
    TOKEN_STATE = auto()

    PROCESSOR_EMISSION = auto()
    SEMANTIC_STATE = auto()
    SYSTEMIC_STRUCTURE = auto()
    PROCESS = auto()

    SIMULATION_TIME = auto()

class ProcessExpressionOperator(Enum):

    CONSTANT = auto()
    DISCRETE_CONSTANT = auto()
    READ = auto()
    ADD = auto()
    SUBTRACT = auto()
    MULTIPLY = auto()
    DIVIDE = auto()
    MODULO = auto()
    POWER = auto()
    NEGATE = auto()
    MIN = auto()
    MAX = auto()

class ProcessConditionOperator(Enum):

    EQUAL = auto()
    NOT_EQUAL = auto()
    LESS = auto()
    LESS_EQUAL = auto()
    GREATER = auto()
    GREATER_EQUAL = auto()
    AND = auto()
    OR = auto()
    NOT = auto()

class ProcessActionKind(Enum):

    SET_STATE_VALUE = auto()
    SET_TOKEN_VALUE = auto()
    EMIT_TOKEN = auto()
    APPLY_STATE_COUPLING = auto()
    SET_COMPONENT_VALUE = auto()
    PROPAGATE_STATE_COUPLINGS = auto()
    ADVANCE_FLOW_BUS = auto()

@dataclass(frozen=True)
class Ref:
    scope: ProcessValueScope
    owner_id: Optional[UUID] = None
    key: Optional[UUID] = None

    def __post_init__(self) -> None:
        if self.scope is ProcessValueScope.SYSTEM_STATE and (
            self.owner_id is None or self.key is None
        ):
            raise ValueError("SYSTEM_STATE requiere owner_id y key.")
        if self.scope is ProcessValueScope.TOKEN_STATE and (
            self.owner_id is not None or self.key is None
        ):
            raise ValueError("TOKEN_STATE requiere key y no requiere owner_id.")
        if self.scope is ProcessValueScope.SIMULATION_TIME and (
            self.owner_id is not None or self.key is not None
        ):
            raise ValueError("SIMULATION_TIME no requiere owner_id ni key.")

    @classmethod
    def from_process_value_ref(cls, reference: ProcessValueRef) -> Ref:
        return cls(
            scope=reference.scope,
            owner_id=reference.state_id,
            key=reference.element_id,
        )

@dataclass(frozen=True)
class Change:
    ref: Ref
    value: StateValue
    operation: str = "set"

class ScopeAdapter(ABC):
    def read(self, context: ExecutionContext, ref: Ref) -> StateValue:
        raise NotImplementedError

    def prepare(self, context: ExecutionContext, change: Change) -> Any:
        raise NotImplementedError

    def commit(self, context: ExecutionContext, prepared: Any) -> None:
        raise NotImplementedError

    def rollback(self, context: ExecutionContext, prepared: Any) -> None:
        raise NotImplementedError

class StateScopeAdapter(ScopeAdapter):
    def read(self, context: ExecutionContext, ref: Ref) -> StateValue:
        if ref.scope is ProcessValueScope.TOKEN_STATE:
            state = context.token.charge if context.token is not None else None
        else:
            state = context.system.states.get(ref.owner_id)
            if state is None:
                for structure in context.system.structures.values():
                    for component in structure.components.values():
                        if component.system_state.identificator.id == ref.owner_id:
                            state = component.system_state
                            break
                    if state is not None:
                        break
        if not isinstance(state, SystemState):
            raise KeyError("La referencia no pertenece al sistema o al token.")
        if ref.key is None:
            raise ValueError("La referencia de estado carece de key.")
        element = state.elements.get(ref.key)
        if isinstance(element, DiscreteStateElement):
            return state.read_discrete_value(ref.key)
        if isinstance(element, VariableElement):
            return state.read_value(ref.key)
        raise KeyError("El elemento no es asignable.")

    def prepare(
        self,
        context: ExecutionContext,
        change: Change,
    ) -> tuple[SystemState, dict[UUID, StateValue], dict[UUID, StateValue]]:
        state = (
            context.system.states.get(change.ref.owner_id)
            if change.ref.scope is ProcessValueScope.SYSTEM_STATE
            else context.token.charge if context.token is not None else None
        )
        if not isinstance(state, SystemState):
            raise KeyError("El Change no tiene un SystemState destino.")
        if change.ref.key is None:
            raise ValueError("El Change carece de key.")
        if isinstance(state.elements.get(change.ref.key), DiscreteStateElement):
            validated = state.validate_state_updates({change.ref.key: change.value})
        elif isinstance(state.elements.get(change.ref.key), VariableElement):
            validated = state.validate_state_updates({change.ref.key: change.value})
        else:
            raise KeyError("El elemento destino no existe.")
        snapshot = {
            element_id: element._value
            for element_id, element in state.elements.items()
        }
        return state, validated, snapshot

    def commit(
        self,
        context: ExecutionContext,
        prepared: tuple[SystemState, dict[UUID, StateValue], dict[UUID, StateValue]],
    ) -> None:
        state, validated, _snapshot = prepared
        state._commit_state_updates(validated, record_history=False)

    def rollback(
        self,
        context: ExecutionContext,
        prepared: tuple[SystemState, dict[UUID, StateValue], dict[UUID, StateValue]],
    ) -> None:
        state, _validated, snapshot = prepared
        for element_id, value in snapshot.items():
            element = state.elements.get(element_id)
            if element is not None:
                element._value = value

@dataclass(frozen=True)
class ChangeSet:
    read_version: int
    changes: tuple[Change, ...] = ()
    priority: int = 0

    def merge(self, other: ChangeSet) -> ChangeSet:
        result: dict[tuple[ProcessValueScope, Optional[UUID], Optional[UUID]], Change] = {}
        for change in self.changes:
            result[(change.ref.scope, change.ref.owner_id, change.ref.key)] = change
        for change in other.changes:
            address = (change.ref.scope, change.ref.owner_id, change.ref.key)
            if address in result:
                raise ValueError("Dos asignaciones distintas escriben el mismo dato.")
            result[address] = change
        if self.read_version != other.read_version:
            raise ValueError("Los ChangeSets deben leer la misma versión.")
        return ChangeSet(
            read_version=self.read_version,
            changes=tuple(result.values()),
            priority=max(self.priority, other.priority),
        )

class Expr:
    """Compatibility expression wrapper with one registered evaluation entry point."""

    _operators: ClassVar[dict[ProcessExpressionOperator, Callable[..., StateValue]]] = {}

    def __init__(self, expression: ProcessExpression) -> None:
        self.expression = expression

    @classmethod
    def register(
        cls,
        operator: ProcessExpressionOperator,
        adapter: Callable[..., StateValue],
    ) -> None:
        cls._operators[operator] = adapter

    def evaluate(self, context: ExecutionContext) -> StateValue:
        adapter = self._operators.get(self.expression.operator)
        if adapter is not None:
            return adapter(context, self.expression)
        return self.expression.evaluate(
            context.system,
            context.token,
            context.now,
        )

class ExecutionContext:
    def __init__(
        self,
        system: System,
        event: Optional[Any] = None,
        token: Optional[Token] = None,
        now: float = 0.0,
        version: int = 0,
        variables: Optional[Mapping[str, Any]] = None,
    ) -> None:
        self.system = system
        self.event = event
        self.token = token
        self.now = now
        self.version = version
        self.variables = dict(variables or {})

class Effect(ABC):
    def prepare(self, context: ExecutionContext) -> Any:
        raise NotImplementedError

    def commit(self, context: ExecutionContext, prepared: Any) -> None:
        raise NotImplementedError

    def rollback(self, context: ExecutionContext, prepared: Any) -> None:
        raise NotImplementedError

class SetValuesEffect(Effect):
    """Prepare and validate all state assignments as one grouped commit."""

    def __init__(
        self,
        assignments: Sequence[tuple[str, Optional[UUID], UUID, ProcessExpression]],
    ) -> None:
        self.assignments = tuple(assignments)

    def prepare_value(
        self,
        context: ExecutionContext,
        assignment: tuple[str, Optional[UUID], UUID, ProcessExpression],
    ) -> tuple[SystemState, UUID, StateValue]:
        kind, owner_id, element_id, expression = assignment
        if kind == "system":
            state = context.system.states.get(owner_id)
            if state is None:
                for structure in context.system.structures.values():
                    for component in structure.components.values():
                        if component.system_state.identificator.id == owner_id:
                            state = component.system_state
                            break
                    if state is not None:
                        break
        elif kind == "component":
            component = context.system.systemic_space.get(owner_id)
            if not isinstance(component, Component):
                raise KeyError("component_id no corresponde a un Component.")
            state = component.system_state
        elif kind == "token":
            if context.token is None or not isinstance(context.token.charge, SystemState):
                raise RuntimeError("SET_TOKEN_VALUE requiere un token con SystemState.")
            state = context.token.charge
        else:
            raise ValueError(f"Tipo de asignación desconocido: {kind}")
        if not isinstance(state, SystemState):
            raise KeyError("El destino de la asignación no es un SystemState.")
        value = Expr(expression).evaluate(context)
        return state, element_id, value

    def prepare(
        self,
        context: ExecutionContext,
    ) -> tuple[
        dict[SystemState, dict[UUID, StateValue]],
        dict[SystemState, dict[UUID, StateValue]],
    ]:
        updates: dict[SystemState, dict[UUID, StateValue]] = {}
        snapshots: dict[SystemState, dict[UUID, StateValue]] = {}
        for assignment in self.assignments:
            state, element_id, value = self.prepare_value(context, assignment)
            if element_id not in state.elements:
                raise KeyError("El elemento destino no pertenece al SystemState.")
            updates.setdefault(state, {})[element_id] = value
            if state not in snapshots:
                snapshots[state] = {}
        for state, state_updates in updates.items():
            snapshots[state] = {
                element_id: state.elements[element_id]._value
                for element_id in state_updates
            }
        return updates, snapshots

    def commit(
        self,
        context: ExecutionContext,
        prepared: tuple[
            dict[SystemState, dict[UUID, StateValue]],
            dict[SystemState, dict[UUID, StateValue]],
        ],
    ) -> None:
        updates, _snapshots = prepared
        validated_by_state = {
            state: state.validate_state_updates(state_updates)
            for state, state_updates in updates.items()
        }
        for state, validated in validated_by_state.items():
            state._commit_state_updates(validated)

    def rollback(
        self,
        context: ExecutionContext,
        prepared: tuple[
            dict[SystemState, dict[UUID, StateValue]],
            dict[SystemState, dict[UUID, StateValue]],
        ],
    ) -> None:
        _updates, snapshots = prepared
        for state, affected in snapshots.items():
            for element_id, value in affected.items():
                element = state.elements.get(element_id)
                if element is not None:
                    element._value = value

class SetStateEffect(Effect):
    def __init__(
        self,
        state_id: UUID,
        element_id: UUID,
        expression: ProcessExpression,
    ) -> None:
        self.state_id = state_id
        self.element_id = element_id
        self.expression = expression

    def prepare(self, context: ExecutionContext) -> tuple[SystemState, dict[UUID, StateValue], dict[UUID, StateValue]]:
        state = context.system.states.get(self.state_id)
        if state is None:
            for structure in context.system.structures.values():
                for component in structure.components.values():
                    if component.system_state.identificator.id == self.state_id:
                        state = component.system_state
                        break
                if state is not None:
                    break
        if not isinstance(state, SystemState):
            raise KeyError("El efecto requiere un SystemState válido.")
        value = Expr(self.expression).evaluate(context)
        validated = state.validate_state_updates({self.element_id: value})
        snapshot = {
            element_id: element._value
            for element_id, element in state.elements.items()
        }
        return state, validated, snapshot

    def commit(
        self,
        context: ExecutionContext,
        prepared: tuple[SystemState, dict[UUID, StateValue], dict[UUID, StateValue]],
    ) -> None:
        state, validated, _snapshot = prepared
        state._commit_state_updates(validated, record_history=False)

    def rollback(
        self,
        context: ExecutionContext,
        prepared: tuple[SystemState, dict[UUID, StateValue], dict[UUID, StateValue]],
    ) -> None:
        state, _validated, snapshot = prepared
        for element_id, value in snapshot.items():
            element = state.elements.get(element_id)
            if element is not None:
                element._value = value

class SetTokenEffect(Effect):
    def __init__(self, element_id: UUID, expression: ProcessExpression) -> None:
        self.element_id = element_id
        self.expression = expression

    def prepare(self, context: ExecutionContext) -> tuple[SystemState, dict[UUID, StateValue], dict[UUID, StateValue]]:
        if context.token is None or not isinstance(context.token.charge, SystemState):
            raise RuntimeError("SET_TOKEN_VALUE requiere un token con SystemState.")
        state = context.token.charge
        value = Expr(self.expression).evaluate(context)
        validated = state.validate_state_updates({self.element_id: value})
        snapshot = {
            element_id: element._value
            for element_id, element in state.elements.items()
        }
        return state, validated, snapshot

    def commit(
        self,
        context: ExecutionContext,
        prepared: tuple[SystemState, dict[UUID, StateValue], dict[UUID, StateValue]],
    ) -> None:
        state, validated, _snapshot = prepared
        state._commit_state_updates(validated, record_history=False)

    def rollback(
        self,
        context: ExecutionContext,
        prepared: tuple[SystemState, dict[UUID, StateValue], dict[UUID, StateValue]],
    ) -> None:
        state, _validated, snapshot = prepared
        for element_id, value in snapshot.items():
            element = state.elements.get(element_id)
            if element is not None:
                element._value = value

class SetComponentEffect(SetStateEffect):
    def __init__(
        self,
        component_id: UUID,
        element_id: UUID,
        expression: ProcessExpression,
    ) -> None:
        super().__init__(component_id, element_id, expression)
        self.component_id = component_id

    def prepare(self, context: ExecutionContext) -> tuple[SystemState, dict[UUID, StateValue], dict[UUID, StateValue]]:
        component = context.system.systemic_space.get(self.component_id)
        if not isinstance(component, Component):
            raise KeyError("component_id no corresponde a un Component.")
        if not any(
            self.component_id in structure.components
            for structure in context.system.structures.values()
        ):
            raise ValueError("El Component destino debe pertenecer a una estructura del System.")
        value = Expr(self.expression).evaluate(context)
        state = component.system_state
        validated = state.validate_state_updates({self.element_id: value})
        snapshot = {
            element_id: element._value
            for element_id, element in state.elements.items()
        }
        return state, validated, snapshot

class ApplyCouplingEffect(Effect):
    def __init__(self, structure_id: UUID, relation_id: UUID) -> None:
        self.structure_id = structure_id
        self.relation_id = relation_id

    def prepare(self, context: ExecutionContext) -> StateCouplingStructure:
        structure = context.system.structures.get(self.structure_id)
        if not isinstance(structure, StateCouplingStructure):
            raise KeyError("La estructura de acoplamiento no pertenece al System.")
        if self.relation_id not in structure.relations:
            raise KeyError("La relación no pertenece a la estructura de acoplamiento.")
        return structure

    def commit(
        self,
        context: ExecutionContext,
        prepared: StateCouplingStructure,
    ) -> None:
        prepared.apply_relation(self.relation_id)

    def rollback(self, context: ExecutionContext, prepared: StateCouplingStructure) -> None:
        return

class PropagateCouplingsEffect(Effect):
    def __init__(self, structure_id: UUID) -> None:
        self.structure_id = structure_id

    def prepare(self, context: ExecutionContext) -> StateCouplingStructure:
        structure = context.system.structures.get(self.structure_id)
        if not isinstance(structure, StateCouplingStructure):
            raise KeyError("La estructura de acoplamiento no pertenece al System.")
        return structure

    def commit(
        self,
        context: ExecutionContext,
        prepared: StateCouplingStructure,
    ) -> None:
        prepared.propagate()

    def rollback(self, context: ExecutionContext, prepared: StateCouplingStructure) -> None:
        return

class AdvanceFlowEffect(Effect):
    def __init__(self, structure_id: UUID, duration: float) -> None:
        self.structure_id = structure_id
        self.duration = duration

    def prepare(self, context: ExecutionContext) -> tuple[FlowBusStructure, float]:
        structure = context.system.structures.get(self.structure_id)
        if not isinstance(structure, FlowBusStructure):
            raise KeyError("El FlowBus no pertenece al System.")
        return structure, self.duration

    def commit(
        self,
        context: ExecutionContext,
        prepared: tuple[FlowBusStructure, float],
    ) -> None:
        structure, duration = prepared
        structure.advance(duration, now=context.now)

    def rollback(self, context: ExecutionContext, prepared: tuple[FlowBusStructure, float]) -> None:
        return

class EmitTokenEffect(Effect):
    def __init__(
        self,
        processor_id: UUID,
        port_id: UUID,
        token_id: Optional[UUID],
    ) -> None:
        self.processor_id = processor_id
        self.port_id = port_id
        self.token_id = token_id

    def prepare(self, context: ExecutionContext) -> tuple[SystemProcessor, UUID, UUID]:
        processor = context.system.processors.get(self.processor_id)
        if processor is None or self.port_id not in processor.ports:
            raise KeyError("El processor o port de EMIT_TOKEN no pertenece al System.")
        token_id = self.token_id or (
            context.token.identificator.id if context.token is not None else None
        )
        if token_id is None or token_id not in processor.token_deposit:
            raise KeyError("El processor no tiene depositado el token a emitir.")
        return processor, self.port_id, token_id

    def commit(
        self,
        context: ExecutionContext,
        prepared: tuple[SystemProcessor, UUID, UUID],
    ) -> None:
        processor, port_id, token_id = prepared
        processor.emit_token(token_id, port_id)

    def rollback(self, context: ExecutionContext, prepared: tuple[SystemProcessor, UUID, UUID]) -> None:
        return

class Step(ABC):
    def execute(self, context: ExecutionContext) -> ChangeSet:
        raise NotImplementedError

class Do(Step):
    def __init__(self, effects: Sequence[Effect]) -> None:
        self.effects = tuple(effects)

    def execute(self, context: ExecutionContext) -> ChangeSet:
        prepared: list[Any] = []
        try:
            for effect in self.effects:
                prepared.append(effect.prepare(context))
            for effect, payload in zip(self.effects, prepared):
                effect.commit(context, payload)
        except Exception:
            for effect, payload in reversed(tuple(zip(self.effects, prepared))):
                effect.rollback(context, payload)
            raise
        return ChangeSet(read_version=context.version)

class SequenceStep(Step):
    def __init__(self, steps: Sequence[Step]) -> None:
        self.steps = tuple(steps)

    def execute(self, context: ExecutionContext) -> ChangeSet:
        result = ChangeSet(read_version=context.version)
        for step in self.steps:
            result = result.merge(step.execute(context))
        return result

class Atomic(Step):
    def __init__(self, steps: Sequence[Step]) -> None:
        self.steps = tuple(steps)

    def execute(self, context: ExecutionContext) -> ChangeSet:
        return SequenceStep(self.steps).execute(context)


Sequence = SequenceStep

class ProcessValueRef(Entity):

    def __init__(
        self,
        systemic_space: SystemicSpace,
        scope: ProcessValueScope,
        element_id: Optional[UUID] = None,
        state_id: Optional[UUID] = None,
    ) -> None:
        super().__init__(systemic_space)
        if scope is ProcessValueScope.SYSTEM_STATE and (
            state_id is None or element_id is None
        ):
            raise ValueError(
                "Una referencia al estado del sistema requiere state_id y element_id."
            )
        if scope is ProcessValueScope.TOKEN_STATE and state_id is not None:
            raise ValueError("Una referencia al token toma su estado del token activador.")
        if scope is ProcessValueScope.TOKEN_STATE and element_id is None:
            raise ValueError("Una lectura del token requiere element_id.")
        if scope is ProcessValueScope.SIMULATION_TIME and (
            element_id is not None or state_id is not None
        ):
            raise ValueError("SIMULATION_TIME no requiere estado ni elemento.")
        if scope in (
            ProcessValueScope.PROCESSOR_EMISSION,
            ProcessValueScope.SEMANTIC_STATE,
            ProcessValueScope.SYSTEMIC_STRUCTURE,
            ProcessValueScope.PROCESS,
        ):
            raise NotImplementedError(
                f"El alcance {scope.name} no tiene un adaptador de lectura."
            )
        self.identificator = Identification(entity=Ontology.EntityType.PROCESS_VALUE)
        self.scope = scope
        self.element_id = element_id
        self.state_id = state_id
        self.space_auto_registry()

class ProcessExpression(Entity):
    def __init__(
        self,
        systemic_space: SystemicSpace,
        operator: ProcessExpressionOperator,
        operands: tuple[UUID, ...] = (),
        value: Optional[StateValue] = None,
        value_ref_id: Optional[UUID] = None,
    ) -> None:
        super().__init__(systemic_space)
        self.identificator = Identification(entity=Ontology.EntityType.PROCESS_EXPRESSION)
        self.operator = operator
        self.operands = operands
        self.value = value
        self.value_ref_id = value_ref_id
        self.space_auto_registry()

    def evaluate(
        self,
        system: System,
        token: Optional[Token],
        now: float = 0.0,
    ) -> StateValue:
        if self.operator in (
            ProcessExpressionOperator.CONSTANT,
            ProcessExpressionOperator.DISCRETE_CONSTANT,
        ):
            if self.value is None or self.operands or self.value_ref_id is not None:
                raise ValueError(
                    f"La expresión {self.operator.name} requiere solo un valor."
                )
            if self.operator is ProcessExpressionOperator.CONSTANT:
                if isinstance(self.value, (str, Enum)) or not isinstance(
                    self.value, (int, float, np.number)
                ):
                    raise TypeError("CONSTANT requiere un valor numérico.")
                result: StateValue = float(self.value)
            else:
                if not isinstance(self.value, (str, int, bool, Enum)):
                    raise TypeError("DISCRETE_CONSTANT requiere un valor categórico.")
                result = self.value
        elif self.operator is ProcessExpressionOperator.READ:
            if self.value_ref_id is None or self.operands or self.value is not None:
                raise ValueError("La expresión READ requiere solo value_ref_id.")
            reference = self.systemic_space.get(self.value_ref_id)
            if not isinstance(reference, ProcessValueRef):
                raise TypeError("value_ref_id debe referir a ProcessValueRef.")
            if reference.scope is ProcessValueScope.SIMULATION_TIME:
                result = now
                if not np.isfinite(result):
                    raise ValueError("El tiempo del proceso debe ser finito.")
                return float(result)
            if reference.scope is not ProcessValueScope.SYSTEM_STATE and (
                reference.scope is not ProcessValueScope.TOKEN_STATE
            ):
                raise NotImplementedError(
                    f"El alcance {reference.scope.name} no tiene un adaptador de lectura."
                )
            if reference.scope is ProcessValueScope.SYSTEM_STATE:
                if reference.state_id is None:
                    raise ValueError("La referencia al estado requiere state_id.")
                state = system.states.get(reference.state_id)
                if state is None:
                    for structure in system.structures.values():
                        for component in structure.components.values():
                            if component.system_state.identificator.id == reference.state_id:
                                state = component.system_state
                                break
                        if state is not None:
                            break
                if state is None:
                    raise KeyError("El estado leído no pertenece al System del proceso.")
            else:
                if token is None:
                    raise RuntimeError("La lectura del estado del token requiere token_id.")
                state = token.charge
                if not isinstance(state, SystemState):
                    raise TypeError("El token activador no contiene un SystemState.")
            if reference.element_id is None:
                raise ValueError("La referencia de estado carece de element_id.")
            referenced_element = state.elements.get(reference.element_id)
            if isinstance(referenced_element, DiscreteStateElement):
                return state.read_discrete_value(reference.element_id)
            raw_value = state.read_element(reference.element_id)
            if isinstance(raw_value, np.ndarray):
                if raw_value.ndim != 0:
                    raise ValueError(
                        "Process requiere valores escalares en esta versión."
                    )
            elif not isinstance(raw_value, (int, float, np.number)):
                raise TypeError("ProcessExpression solo puede leer valores numéricos.")
            if np.asarray(raw_value).ndim != 0:
                raise ValueError("Process requiere valores escalares en esta versión.")
            result = float(raw_value)
        else:
            if self.value is not None or self.value_ref_id is not None:
                raise ValueError("Solo CONSTANT y READ aceptan un valor directo.")
            values = []
            for operand_id in self.operands:
                operand = self.systemic_space.get(operand_id)
                if not isinstance(operand, ProcessExpression):
                    raise TypeError("Los operandos deben referir a ProcessExpression.")
                values.append(operand.evaluate(system, token, now))
            if any(
                isinstance(value, (str, bool, Enum))
                or not isinstance(value, (int, float, np.number))
                for value in values
            ):
                raise TypeError("Las operaciones aritméticas requieren operandos numéricos.")
            values = [float(value) for value in values]
            arities = {
                ProcessExpressionOperator.NEGATE: 1,
                ProcessExpressionOperator.ADD: 2,
                ProcessExpressionOperator.SUBTRACT: 2,
                ProcessExpressionOperator.MULTIPLY: 2,
                ProcessExpressionOperator.DIVIDE: 2,
                ProcessExpressionOperator.MODULO: 2,
                ProcessExpressionOperator.POWER: 2,
                ProcessExpressionOperator.MIN: 2,
                ProcessExpressionOperator.MAX: 2,
            }
            if len(values) != arities[self.operator]:
                raise ValueError(
                    f"{self.operator.name} requiere {arities[self.operator]} operandos."
                )
            if self.operator is ProcessExpressionOperator.ADD:
                result = values[0] + values[1]
            elif self.operator is ProcessExpressionOperator.SUBTRACT:
                result = values[0] - values[1]
            elif self.operator is ProcessExpressionOperator.MULTIPLY:
                result = values[0] * values[1]
            elif self.operator is ProcessExpressionOperator.DIVIDE:
                result = values[0] / values[1]
            elif self.operator is ProcessExpressionOperator.MODULO:
                result = values[0] % values[1]
            elif self.operator is ProcessExpressionOperator.POWER:
                with np.errstate(invalid="ignore", over="ignore", divide="ignore"):
                    result = np.power(values[0], values[1])
            elif self.operator is ProcessExpressionOperator.NEGATE:
                result = -values[0]
            elif self.operator is ProcessExpressionOperator.MIN:
                result = min(values)
            else:
                result = max(values)
        if isinstance(result, (str, bool, Enum)):
            return result
        if isinstance(result, int):
            return result
        if not isinstance(result, (int, float, np.number)):
            raise TypeError("La expresión del proceso produjo un valor no escalar.")
        if not np.isfinite(result):
            raise ValueError("La expresión del proceso produjo un valor no finito.")
        return float(result)

class ProcessCondition(Entity):
    def __init__(
        self,
        systemic_space: SystemicSpace,
        operator: ProcessConditionOperator,
        operands: tuple[UUID, ...],
    ) -> None:
        super().__init__(systemic_space)
        self.identificator = Identification(entity=Ontology.EntityType.PROCESS_CONDITION)
        self.operator = operator
        self.operands = operands
        self.space_auto_registry()

    def evaluate(
        self,
        system: System,
        token: Optional[Token],
        now: float = 0.0,
    ) -> bool:
        expected_arity = {
            ProcessConditionOperator.NOT: 1,
            ProcessConditionOperator.AND: 2,
            ProcessConditionOperator.OR: 2,
            ProcessConditionOperator.EQUAL: 2,
            ProcessConditionOperator.NOT_EQUAL: 2,
            ProcessConditionOperator.LESS: 2,
            ProcessConditionOperator.LESS_EQUAL: 2,
            ProcessConditionOperator.GREATER: 2,
            ProcessConditionOperator.GREATER_EQUAL: 2,
        }[self.operator]
        if len(self.operands) != expected_arity:
            raise ValueError(
                f"{self.operator.name} requiere {expected_arity} operandos."
            )
        values = []
        for operand_id in self.operands:
            operand = self.systemic_space.get(operand_id)
            if isinstance(operand, ProcessExpression):
                values.append(operand.evaluate(system, token, now))
            elif isinstance(operand, ProcessCondition):
                values.append(operand.evaluate(system, token, now))
            else:
                raise TypeError("Los operandos deben ser expresiones o condiciones.")
        if self.operator in (
            ProcessConditionOperator.LESS,
            ProcessConditionOperator.LESS_EQUAL,
            ProcessConditionOperator.GREATER,
            ProcessConditionOperator.GREATER_EQUAL,
        ) and any(
            isinstance(value, (str, bool, Enum))
            or not isinstance(value, (int, float, np.number))
            for value in values
        ):
            raise TypeError("Las comparaciones de orden requieren valores numéricos.")
        if self.operator is ProcessConditionOperator.NOT:
            return not bool(values[0])
        if self.operator is ProcessConditionOperator.AND:
            return bool(values[0]) and bool(values[1])
        if self.operator is ProcessConditionOperator.OR:
            return bool(values[0]) or bool(values[1])
        if self.operator is ProcessConditionOperator.EQUAL:
            return values[0] == values[1]
        if self.operator is ProcessConditionOperator.NOT_EQUAL:
            return values[0] != values[1]
        if self.operator is ProcessConditionOperator.LESS:
            return values[0] < values[1]
        if self.operator is ProcessConditionOperator.LESS_EQUAL:
            return values[0] <= values[1]
        if self.operator is ProcessConditionOperator.GREATER:
            return values[0] > values[1]
        return values[0] >= values[1]

class ProcessTrigger(Entity):

    def __init__(self, systemic_space: SystemicSpace, kind: ProcessTriggerKind, processor_id: Optional[UUID] = None,
        condition_id: Optional[UUID] = None, interval: Optional[float] = None, initial_delay: Optional[float] = None,
        scheduled_at: Optional[datetime] = None,) -> None:

        super().__init__(systemic_space)
        if kind is ProcessTriggerKind.TOKEN_RECEIVED and processor_id is None:
            raise ValueError("TOKEN_RECEIVED requiere processor_id.")
        if kind is ProcessTriggerKind.CONDITION and condition_id is None:
            raise ValueError("CONDITION requiere condition_id.")
        if kind is ProcessTriggerKind.INTERVAL:
            if interval is None or not np.isfinite(interval) or interval <= 0:
                raise ValueError("INTERVAL requiere un intervalo finito y positivo.")
            if initial_delay is not None and (
                not np.isfinite(initial_delay) or initial_delay < 0
            ):
                raise ValueError("initial_delay debe ser finito y no negativo.")
        elif interval is not None:
            raise ValueError("interval solo aplica al trigger INTERVAL.")
        elif initial_delay is not None:
            raise ValueError("initial_delay solo aplica al trigger INTERVAL.")
        if kind is ProcessTriggerKind.CALENDAR:
            if not isinstance(scheduled_at, datetime):
                raise ValueError("CALENDAR requiere scheduled_at como datetime.")
            SimulationClock(scheduled_at)
        elif scheduled_at is not None:
            raise ValueError("scheduled_at solo aplica al trigger CALENDAR.")
        self.identificator = Identification(entity=Ontology.EntityType.PROCESS_TRIGGER)
        self.kind = kind
        self.processor_id = processor_id
        self.condition_id = condition_id
        self.interval = interval
        self.initial_delay = initial_delay
        self.scheduled_at = scheduled_at
        self.space_auto_registry()

class ProcessAction(Entity):
    def __init__(
        self, systemic_space: SystemicSpace, kind: ProcessActionKind, expression_id: Optional[UUID] = None, state_id: Optional[UUID] = None,
        element_id: Optional[UUID] = None, processor_id: Optional[UUID] = None, port_id: Optional[UUID] = None, token_id: Optional[UUID] = None,
        structure_id: Optional[UUID] = None, relation_id: Optional[UUID] = None,
        component_id: Optional[UUID] = None, duration: Optional[float] = None,) -> None:
        super().__init__(systemic_space)

        if kind in (
            ProcessActionKind.SET_STATE_VALUE,
            ProcessActionKind.SET_TOKEN_VALUE,
            ProcessActionKind.SET_COMPONENT_VALUE,
        ) and (expression_id is None or element_id is None):
            raise ValueError("Una acción SET requiere expression_id y element_id.")
        if kind is ProcessActionKind.SET_STATE_VALUE and state_id is None:
            raise ValueError("SET_STATE_VALUE requiere state_id.")
        if kind is ProcessActionKind.SET_TOKEN_VALUE and state_id is not None:
            raise ValueError("SET_TOKEN_VALUE usa el token activador como estado.")
        if kind is ProcessActionKind.SET_COMPONENT_VALUE and component_id is None:
            raise ValueError("SET_COMPONENT_VALUE requiere component_id.")
        if kind is ProcessActionKind.EMIT_TOKEN and (
            processor_id is None or port_id is None
        ):
            raise ValueError("EMIT_TOKEN requiere processor_id y port_id.")
        if kind is ProcessActionKind.APPLY_STATE_COUPLING and (
            structure_id is None or relation_id is None
        ):
            raise ValueError(
                "APPLY_STATE_COUPLING requiere structure_id y relation_id."
            )
        if kind is ProcessActionKind.PROPAGATE_STATE_COUPLINGS and structure_id is None:
            raise ValueError(
                "PROPAGATE_STATE_COUPLINGS requiere structure_id."
            )
        if kind is ProcessActionKind.ADVANCE_FLOW_BUS:
            if structure_id is None or duration is None:
                raise ValueError(
                    "ADVANCE_FLOW_BUS requiere structure_id y duration positivo."
                )
            if isinstance(duration, bool) or not isinstance(
                duration, (int, float, np.number)
            ):
                raise TypeError("duration debe ser un número.")
            if not np.isfinite(duration) or duration <= 0:
                raise ValueError("duration debe ser finito y positivo.")
        elif duration is not None:
            raise ValueError("duration solo aplica a ADVANCE_FLOW_BUS.")
        
        self.identificator = Identification(entity=Ontology.EntityType.PROCESS_ACTION)
        self.kind = kind
        self.expression_id = expression_id
        self.state_id = state_id
        self.element_id = element_id
        self.processor_id = processor_id
        self.port_id = port_id
        self.token_id = token_id
        self.structure_id = structure_id
        self.relation_id = relation_id
        self.component_id = component_id
        self.duration = duration
        self.space_auto_registry()

class Process(Entity):
    
    def __init__(self, systemic_space: SystemicSpace, system_id: UUID, label: Optional[str] = None,) -> None:

        super().__init__(systemic_space)
        self.identificator = Identification(entity=Ontology.EntityType.PROCESS,label=label,)

        self.system_id = system_id
        self.trigger_ids: list[UUID] = []
        self.action_ids: list[UUID] = []
        self._subscription_version: int = 0
        self.body: Sequence = Sequence(())
        self._body_effects: dict[str, list[Effect]] = {
            "assignments": [],
            "couplings": [],
            "propagations": [],
            "flows": [],
            "emissions": [],
        }
        self._set_assignments: list[
            tuple[str, Optional[UUID], UUID, ProcessExpression]
        ] = []
        self.space_auto_registry()

    def add_trigger(self, trigger_id: UUID) -> None:
        trigger = self.systemic_space.get(trigger_id)
        if not isinstance(trigger, ProcessTrigger):
            raise KeyError("El ID indicado no es un ProcessTrigger.")
        if trigger_id not in self.trigger_ids:
            self.trigger_ids.append(trigger_id)

    def add_action(self, action_id: UUID) -> None:
        action = self.systemic_space.get(action_id)
        if not isinstance(action, ProcessAction):
            raise KeyError("    El ID indicado no es un ProcessAction.")
        if action_id in self.action_ids:
            return
        self._translate_action(action)
        self.action_ids.append(action_id)

    def _translate_action(self, action: ProcessAction) -> None:
        expression = (
            None
            if action.expression_id is None
            else self.systemic_space.get(action.expression_id)
        )
        if action.kind in (
            ProcessActionKind.SET_STATE_VALUE,
            ProcessActionKind.SET_TOKEN_VALUE,
            ProcessActionKind.SET_COMPONENT_VALUE,
        ):
            if not isinstance(expression, ProcessExpression):
                raise TypeError("Una acción SET requiere una ProcessExpression.")
            if action.kind is ProcessActionKind.SET_STATE_VALUE:
                if action.state_id is None or action.element_id is None:
                    raise ValueError("SET_STATE_VALUE requiere state_id y element_id.")
                self._set_assignments.append((
                    "system",
                    action.state_id,
                    action.element_id,
                    expression,
                ))
            elif action.kind is ProcessActionKind.SET_COMPONENT_VALUE:
                if action.component_id is None or action.element_id is None:
                    raise ValueError("SET_COMPONENT_VALUE requiere component_id y element_id.")
                self._set_assignments.append((
                    "component",
                    action.component_id,
                    action.element_id,
                    expression,
                ))
            else:
                if action.element_id is None:
                    raise ValueError("SET_TOKEN_VALUE requiere element_id.")
                self._set_assignments.append((
                    "token",
                    None,
                    action.element_id,
                    expression,
                ))
        elif action.kind is ProcessActionKind.APPLY_STATE_COUPLING:
            if action.structure_id is None or action.relation_id is None:
                raise ValueError("APPLY_STATE_COUPLING requiere structure_id y relation_id.")
            self._body_effects["couplings"].append(
                ApplyCouplingEffect(action.structure_id, action.relation_id)
            )
        elif action.kind is ProcessActionKind.PROPAGATE_STATE_COUPLINGS:
            if action.structure_id is None:
                raise ValueError("PROPAGATE_STATE_COUPLINGS requiere structure_id.")
            self._body_effects["propagations"].append(
                PropagateCouplingsEffect(action.structure_id)
            )
        elif action.kind is ProcessActionKind.ADVANCE_FLOW_BUS:
            if action.structure_id is None or action.duration is None:
                raise ValueError("ADVANCE_FLOW_BUS requiere structure_id y duration.")
            self._body_effects["flows"].append(
                AdvanceFlowEffect(action.structure_id, action.duration)
            )
        elif action.kind is ProcessActionKind.EMIT_TOKEN:
            if action.processor_id is None or action.port_id is None:
                raise ValueError("EMIT_TOKEN requiere processor_id y port_id.")
            self._body_effects["emissions"].append(
                EmitTokenEffect(
                    action.processor_id,
                    action.port_id,
                    action.token_id,
                )
            )
        else:
            raise ValueError(f"La acción {action.kind.name} no tiene traducción.")
        ordered_effect_groups: list[Step] = []
        if self._set_assignments:
            ordered_effect_groups.append(
                Do((SetValuesEffect(tuple(self._set_assignments)),))
            )
        for phase in (
            "couplings",
            "propagations",
            "flows",
            "emissions",
        ):
            if self._body_effects[phase]:
                ordered_effect_groups.append(
                    Do(tuple(self._body_effects[phase]))
                )
        self.body = SequenceStep(tuple(ordered_effect_groups))

    def execute(
        self,
        trigger_id: UUID,
        token_id: Optional[UUID] = None,
        now: float = 0.0,
        condition_result: Optional[bool] = None,
    ) -> bool:

        system = self.systemic_space.get(self.system_id)
        trigger = self.systemic_space.get(trigger_id)
        if not np.isfinite(now):
            raise ValueError("now debe ser un tiempo de simulación finito.")

        if not isinstance(system, System) or self.identificator.id not in system.processes:
            raise ValueError("Process debe estar suscrito al System declarado.")
        if trigger_id not in self.trigger_ids or not isinstance(trigger, ProcessTrigger):
            raise ValueError("El trigger no pertenece a este Process.")
        
        token = self.systemic_space.get(token_id) if token_id is not None else None
        
        if token_id is not None and not isinstance(token, Token):
            raise KeyError("token_id no corresponde a un Token.")
        if trigger.kind is ProcessTriggerKind.TOKEN_RECEIVED:
            if trigger.processor_id is None:
                raise ValueError("TOKEN_RECEIVED requiere processor_id.")
            receiver = system.processors.get(trigger.processor_id)

            if (receiver is None or token_id is None or token_id not in receiver.token_deposit):
                raise ValueError("TOKEN_RECEIVED solo se ejecuta para un token depositado en el processor configurado.")
            
        if trigger.condition_id is not None:
            condition = self.systemic_space.get(trigger.condition_id)
            if not isinstance(condition, ProcessCondition):
                raise TypeError("condition_id debe referir a ProcessCondition.")
            active = (
                condition_result
                if condition_result is not None
                else condition.evaluate(system, token, now)
            )
            if not active:
                return False

        emission_ids: list[UUID] = []
        for effect in self._body_effects["emissions"]:
            if isinstance(effect, EmitTokenEffect):
                emission_id = effect.token_id or (
                    token.identificator.id if token is not None else None
                )
                if emission_id is not None:
                    emission_ids.append(emission_id)
        if len(emission_ids) != len(set(emission_ids)):
            raise ValueError("Un Process no puede emitir el mismo token más de una vez.")

        states_to_restore: dict[SystemState, dict[UUID, Any]] = {}
        for state in tuple(system.states.values()) + tuple(
            component.system_state
            for structure in system.structures.values()
            for component in structure.components.values()
        ):
            if state not in states_to_restore:
                states_to_restore[state] = {
                    element_id: element._value
                    for element_id, element in state.elements.items()
                }
        if isinstance(token, Token) and isinstance(token.charge, SystemState):
            if token.charge not in states_to_restore:
                states_to_restore[token.charge] = {
                    element_id: element._value
                    for element_id, element in token.charge.elements.items()
                }

        processor_deposits = {
            processor.identificator.id: dict(processor.token_deposit)
            for processor in system.processors.values()
        }
        processor_ports = {
            processor.identificator.id: {
                port_id: dict(port.token_queue)
                for port_id, port in processor.ports.items()
            }
            for processor in system.processors.values()
        }
        history = system.processes.history
        history_samples = (
            None if history is None else tuple(history.samples)
        )
        history_events = (
            None if history is None else tuple(history.discrete_events)
        )

        try:
            context = ExecutionContext(
                system=system,
                token=token,
                now=now,
                variables={"trigger_id": trigger_id},
            )
            self.body.execute(context)
        except Exception:
            for state, element_values in states_to_restore.items():
                for element_id, value in element_values.items():
                    element = state.elements.get(element_id)
                    if element is not None:
                        element._value = value
            for processor_id, deposited in processor_deposits.items():
                processor = system.processors.get(processor_id)
                if processor is not None:
                    processor.token_deposit.clear()
                    processor.token_deposit.update(deposited)
                    for port_id, queued in processor_ports[processor_id].items():
                        port = processor.ports.get(port_id)
                        if port is not None:
                            port.token_queue.clear()
                            port.token_queue.update(queued)
            if history is not None:
                history.samples[:] = history_samples or ()
                history.discrete_events[:] = history_events or ()
            raise
        return True

class ProcessHistory:
    def __init__(
        self,
        system: System,
        runtime: SimulationRuntime,
    ) -> None:
        self._system = system
        self._runtime = runtime
        self._history: Optional[TemporalHistory] = None

    @property
    def history(self) -> Optional[TemporalHistory]:
        return self._history

    def enable(self) -> TemporalHistory:
        if self._history is None:
            self._history = TemporalHistory()
        for state in self._states():
            self._attach_state(state)
        return self._history

    def description_subscribed(self, description: Entity) -> None:
        if isinstance(description, SystemState):
            self._attach_state(description)
        elif isinstance(description, SystemStructure):
            for component in description.components.values():
                self._attach_state(component.system_state)

    def record_discrete(
        self,
        state_id: UUID,
        element_id: UUID,
        value: DiscreteValue,
        simulation_time: Optional[float] = None,
    ) -> DiscreteStateEvent:
        if self._history is None:
            raise RuntimeError("Activa el historial con enable_history() primero.")
        state = next(
            (
                candidate
                for candidate in self._states()
                if candidate.identificator.id == state_id
            ),
            None,
        )
        if state is None:
            raise KeyError("state_id no pertenece a este System.")
        if element_id not in state.elements:
            raise KeyError("element_id no pertenece al SystemState indicado.")
        now = (
            self._runtime.simulation_time
            if simulation_time is None
            else simulation_time
        )
        return self._history.record_discrete(state_id, element_id, value, now)

    def _states(self) -> tuple[SystemState, ...]:
        states = dict(self._system.states)
        for structure in self._system.structures.values():
            for component in structure.components.values():
                state = component.system_state
                states[state.identificator.id] = state
        return tuple(states.values())

    def _attach_state(self, state: SystemState) -> None:
        if self._history is not None:
            self._history.attach_state(
                state,
                lambda: self._runtime.simulation_time,
            )

class SimulationRuntime:
    def __init__(
        self,
        system: System,
        processes: ProcessManager,
    ) -> None:
        self._system = system
        self._processes = processes
        self._simpy_environment: Optional[sim.Environment] = None
        self._simpy_scheduled: set[tuple[UUID, UUID]] = set()
        self._simpy_processes: dict[
            tuple[UUID, UUID],
            Any,
        ] = {}
        self._condition_edges: dict[tuple[UUID, UUID], bool] = {}
        self._condition_poll_scheduled = False
        self._condition_poll_interval: Optional[float] = None
        self._simulation_time = 0.0
        self._calendar_clock: Optional[SimulationClock] = None

    @property
    def simulation_time(self) -> float:
        if self._simpy_environment is not None:
            return float(self._simpy_environment.now)
        return self._simulation_time

    @property
    def simulation_datetime(self) -> Optional[datetime]:
        if self._calendar_clock is None:
            return None
        return self._calendar_clock.to_datetime(self.simulation_time)

    def run_process(
        self,
        process_id: UUID,
        trigger_id: UUID,
        token_id: Optional[UUID] = None,
        now: float = 0.0,
    ) -> bool:
        process = self._processes.get(process_id)
        if process is None:
            raise KeyError("El Process no pertenece a este System.")
        if not np.isfinite(now):
            raise ValueError("now debe ser un tiempo de simulación finito.")
        self._simulation_time = float(now)
        return process.execute(trigger_id, token_id=token_id, now=now)

    def trigger_processes(
        self,
        kind: ProcessTriggerKind,
        processor_id: Optional[UUID] = None,
        token_id: Optional[UUID] = None,
        now: float = 0.0,
    ) -> int:
        if not np.isfinite(now):
            raise ValueError("now debe ser un tiempo de simulación finito.")
        self._simulation_time = float(now)
        executed = 0

        for process in tuple(self._processes.values()):
            for trigger_id in tuple(process.trigger_ids):
                trigger = self._system.systemic_space.get(trigger_id)
                if not isinstance(trigger, ProcessTrigger) or trigger.kind is not kind:
                    continue
                if kind is ProcessTriggerKind.TOKEN_RECEIVED:
                    if trigger.processor_id != processor_id:
                        continue
                    if token_id is None:
                        raise ValueError("TOKEN_RECEIVED requiere token_id.")
                if kind is ProcessTriggerKind.INTERVAL:
                    continue
                if kind is ProcessTriggerKind.CALENDAR:
                    continue
                if kind is ProcessTriggerKind.CONDITION:
                    if trigger.condition_id is None:
                        raise ValueError("CONDITION requiere condition_id.")
                    condition = self._system.systemic_space.get(trigger.condition_id)
                    if not isinstance(condition, ProcessCondition):
                        raise TypeError("condition_id debe referir a ProcessCondition.")
                    active = condition.evaluate(self._system, None, now)
                    edge_key = (process.identificator.id, trigger_id)
                    previous = self._condition_edges.get(edge_key, False)
                    self._condition_edges[edge_key] = active
                    if not active or previous:
                        continue
                if process.execute(
                    trigger_id,
                    token_id=token_id,
                    now=now,
                    condition_result=(
                        active
                        if kind is ProcessTriggerKind.CONDITION
                        else None
                    ),
                ):
                    executed += 1
        return executed

    def run_condition_processes(self, now: float = 0.0) -> int:
        return self.trigger_processes(
            ProcessTriggerKind.CONDITION,
            now=now,
        )

    def cancel_process(self, process_id: UUID) -> None:
        for key in tuple(self._simpy_processes):
            scheduled_process_id, _trigger_id = key
            if scheduled_process_id != process_id:
                continue
            self._simpy_processes.pop(key)
            self._simpy_scheduled.discard(key)

    def resubscribe_process(self, process: Process) -> None:
        process._subscription_version += 1
        for key in tuple(self._simpy_scheduled):
            if key[0] == process.identificator.id:
                self._simpy_scheduled.discard(key)
                self._simpy_processes.pop(key, None)

    def run_simpy (
        self,
        until: float,
        environment: Optional[sim.Environment] = None,
        calendar_origin: Optional[datetime] = None,
        condition_interval: float = 1.0,
    ) -> sim.Environment:
        if not np.isfinite(until) or until <= 0:
            raise ValueError("until debe ser un tiempo finito mayor que cero.")
        if not np.isfinite(condition_interval) or condition_interval <= 0:
            raise ValueError("condition_interval debe ser finito y positivo.")
        if environment is None:
            environment = (
                self._simpy_environment
                if self._simpy_environment is not None
                else sim.Environment()
            )
        requested_clock = (
            SimulationClock(calendar_origin)
            if calendar_origin is not None
            else None
        )
        if until <= environment.now:
            raise ValueError("until debe ser mayor que el tiempo actual de SimPy.")
        if calendar_origin is not None:
            if (
                self._calendar_clock is not None
                and requested_clock is not None
                and self._calendar_clock.origin != requested_clock.origin
            ):
                raise ValueError("calendar_origin no puede cambiar durante la simulación.")
        if environment is not self._simpy_environment:
            self._simpy_environment = environment
            self._simpy_scheduled.clear()
            self._simpy_processes.clear()
            self._condition_edges.clear()
            self._condition_poll_scheduled = False
            self._condition_poll_interval = None
        if requested_clock is not None:
            self._calendar_clock = requested_clock

        scheduled_intervals: list[tuple[Process, UUID, float, float]] = []
        scheduled_calendar: list[tuple[Process, UUID, float]] = []
        has_condition_triggers = False
        for process in self._processes.values():
            for trigger_id in process.trigger_ids:
                if (process.identificator.id, trigger_id) in self._simpy_scheduled:
                    continue
                trigger = self._system.systemic_space.get(trigger_id)
                if isinstance(trigger, ProcessTrigger) and trigger.kind is ProcessTriggerKind.INTERVAL:
                    if trigger.interval is None:
                        raise ValueError("Un trigger INTERVAL requiere interval.")
                    initial_delay = (
                        trigger.interval
                        if trigger.initial_delay is None
                        else trigger.initial_delay
                    )
                    scheduled_intervals.append(
                        (process, trigger_id, trigger.interval, initial_delay)
                    )
                elif (
                    isinstance(trigger, ProcessTrigger)
                    and trigger.kind is ProcessTriggerKind.CALENDAR
                ):
                    if trigger.scheduled_at is None:
                        raise ValueError("Un trigger CALENDAR requiere scheduled_at.")
                    if self._calendar_clock is None:
                        raise ValueError(
                            "CALENDAR requiere calendar_origin al iniciar la simulación."
                        )
                    scheduled_time = self._calendar_clock.to_simulation_time(
                        trigger.scheduled_at
                    )
                    if scheduled_time < environment.now:
                        raise ValueError("El evento CALENDAR está en el pasado.")
                    scheduled_calendar.append(
                        (process, trigger_id, scheduled_time - environment.now)
                    )
                elif (
                    isinstance(trigger, ProcessTrigger)
                    and trigger.kind is ProcessTriggerKind.CONDITION
                ):
                    has_condition_triggers = True
        if (
            has_condition_triggers
            and self._condition_poll_scheduled
            and self._condition_poll_interval != float(condition_interval)
        ):
            raise ValueError(
                "condition_interval no puede cambiar durante una simulación."
            )

        def repeat(
            process: Process,
            trigger_id: UUID,
            interval: float,
            initial_delay: float,
        ) -> Any:
            process_version = process._subscription_version
            yield environment.timeout(initial_delay)
            while True:
                if process.identificator.id not in self._processes:
                    return
                if process._subscription_version != process_version:
                    return
                process.execute(trigger_id, now=environment.now)
                yield environment.timeout(interval)

        for process, trigger_id, interval, initial_delay in scheduled_intervals:
            scheduled_process = environment.process(
                repeat(process, trigger_id, interval, initial_delay)
            )
            key = (process.identificator.id, trigger_id)
            self._simpy_scheduled.add(key)
            self._simpy_processes[key] = scheduled_process
        for process, trigger_id, delay in scheduled_calendar:

            def at_calendar_time(
                scheduled_process: Process,
                scheduled_trigger_id: UUID,
                scheduled_delay: float,
            ) -> Any:
                process_version = scheduled_process._subscription_version
                yield environment.timeout(scheduled_delay)
                if scheduled_process.identificator.id not in self._processes:
                    return
                if scheduled_process._subscription_version != process_version:
                    return
                scheduled_process.execute(
                    scheduled_trigger_id,
                    now=environment.now,
                )

            scheduled_process = environment.process(
                at_calendar_time(process, trigger_id, delay)
            )
            key = (process.identificator.id, trigger_id)
            self._simpy_scheduled.add(key)
            self._simpy_processes[key] = scheduled_process
        if has_condition_triggers and not self._condition_poll_scheduled:
            self._condition_poll_interval = float(condition_interval)

            def poll_conditions() -> Any:
                while True:
                    self._processes.run_condition_processes(now=environment.now)
                    yield environment.timeout(condition_interval)

            environment.process(poll_conditions())
            self._condition_poll_scheduled = True
        environment.run(until=until)
        self._simulation_time = float(environment.now)
        return environment

class ProcessManager(MutableMapping[UUID, Process]):
    def __init__(self, system: System) -> None:
        self._system = system
        self._items: dict[UUID, Process] = {}
        self._runtime = SimulationRuntime(system, self)
        self._history = ProcessHistory(system, self._runtime)

    def __getitem__(self, process_id: UUID) -> Process:
        return self._items[process_id]

    def __setitem__(self, process_id: UUID, process: Process) -> None:
        if not isinstance(process, Process):
            raise TypeError("Solo se pueden registrar instancias de Process.")
        if process.identificator.id != process_id:
            raise ValueError("La clave debe coincidir con el ID del Process.")
        if process.system_id != self._system.identificator.id:
            raise ValueError("El Process fue declarado para otro System.")
        self._runtime.resubscribe_process(process)
        self._items[process_id] = process

    def __delitem__(self, process_id: UUID) -> None:
        process = self._items.get(process_id)
        if process is not None:
            process._subscription_version += 1
        self._runtime.cancel_process(process_id)
        del self._items[process_id]

    def __iter__(self) -> Iterator[UUID]:
        return iter(self._items)

    def __len__(self) -> int:
        return len(self._items)

    @property
    def simulation_time(self) -> float:
        return self._runtime.simulation_time

    @property
    def simulation_datetime(self) -> Optional[datetime]:
        return self._runtime.simulation_datetime

    @property
    def history(self) -> Optional[TemporalHistory]:
        return self._history.history

    def description_subscribed(self, description: Entity) -> None:
        self._history.description_subscribed(description)

    def enable_history(self) -> TemporalHistory:
        return self._history.enable()

    def record_discrete(
        self,
        state_id: UUID,
        element_id: UUID,
        value: DiscreteValue,
        simulation_time: Optional[float] = None,
    ) -> DiscreteStateEvent:
        return self._history.record_discrete(
            state_id,
            element_id,
            value,
            simulation_time,
        )

    def run_process(
        self,
        process_id: UUID,
        trigger_id: UUID,
        token_id: Optional[UUID] = None,
        now: float = 0.0,
    ) -> bool:
        return self._runtime.run_process(
            process_id,
            trigger_id,
            token_id,
            now,
        )

    def trigger_processes(
        self,
        kind: ProcessTriggerKind,
        processor_id: Optional[UUID] = None,
        token_id: Optional[UUID] = None,
        now: float = 0.0,
    ) -> int:
        return self._runtime.trigger_processes(
            kind,
            processor_id,
            token_id,
            now,
        )

    def run_condition_processes(self, now: float = 0.0) -> int:
        return self._runtime.run_condition_processes(now)

    def run_simpy(
        self,
        until: float,
        environment: Optional[sim.Environment] = None,
        calendar_origin: Optional[datetime] = None,
        condition_interval: float = 1.0,
    ) -> sim.Environment:
        return self._runtime.run_simpy(
            until,
            environment,
            calendar_origin,
            condition_interval,
        )

# =================================
# SYSTEM PROCESSOR
# =================================

class Token(Entity):

    def __init__(self, systemic_space : SystemicSpace, charged : bool = False, label: Optional[str] = None):

        super().__init__(systemic_space = systemic_space)
        self.identificator : Identification = Identification(
            entity = Ontology.EntityType.TOKEN,
            label = label,
        )
        self.space_auto_registry()

        self.charge : System | SystemState = System(systemic_space = systemic_space) if charged else SystemState(systemic_space = systemic_space)

    def inject_description(self, system : UUID, system_element : UUID) -> None:
        system_entity : System = self.systemic_space.get(system)
        system_entity.suscribe_systemic_description(system_element)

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
        if self.system_id is not None:
            system = self.systemic_space.get(self.system_id)
            if not isinstance(system, System):
                raise RuntimeError("El System vinculado al processor no es válido.")
            system.processes.trigger_processes(
                ProcessTriggerKind.TOKEN_RECEIVED,
                processor_id=self.identificator.id,
                token_id=token_id,
                now=system.processes.simulation_time,
            )

    def process_token(self, token_id: UUID, transition: Callable[[StateTransducer, StateTransducer],TokenProcessingResult,], 
    token_writable_elements: Optional[set[UUID]] = None, processor_writable_elements: Optional[set[UUID]] = None,) -> TokenProcessingResult:
    
        """Apply one domain rule to a deposited token and this processor's state.

        The transition reads through token_state and processor_state bridges, then
        returns proposed writes. Both states validate the proposals before either
        state is mutated.
        """
        token = self.token_deposit.get(token_id)

        if token is None:
            raise KeyError("El procesador no contiene el token indicado.")
        if not isinstance(token.charge, SystemState):
            raise TypeError("El token debe contener un SystemState para procesarse.")
        if self.system_state is None:
            raise RuntimeError("El procesador debe vincular su SystemState antes de procesar.")

        token_state = token.charge
        processor_state = self.system_state
        
        if token_state.systemic_space is not self.systemic_space:
            raise ValueError("El estado del token pertenece a otro espacio sistémico.")

        token_bridge = StateTransducer(consumer=processor_state, provider=token_state,)
        processor_bridge = StateTransducer(consumer=token_state, provider=processor_state,)

        result = transition(token_bridge, processor_bridge)

        if not isinstance(result, TokenProcessingResult):
            raise TypeError("La regla debe devolver una instancia de TokenProcessingResult.")

        token_permissions = set(token_writable_elements or ())
        processor_permissions = set(processor_writable_elements or ())
        unauthorized_token_updates = result.token_updates.keys() - token_permissions
        unauthorized_processor_updates = (
            result.processor_updates.keys() - processor_permissions
        )
        if unauthorized_token_updates or unauthorized_processor_updates:
            raise PermissionError(
                "La regla propuso cambios fuera de los permisos de escritura."
            )

        validated_token_updates = token_state.validate_values(result.token_updates)
        validated_processor_updates = processor_state.validate_values(
            result.processor_updates
        )

        token_state._commit_validated_values(validated_token_updates)
        processor_state._commit_validated_values(validated_processor_updates)
        return result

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

# ============================
# SYSTEM STRUCTURES
# ============================

class Component(Entity):

    def __init__(self, systemic_space: SystemicSpace, is_system: bool = False, label: Optional[str] = None, ) -> None:

        super().__init__(systemic_space = systemic_space)
        self.identificator : Identification = Identification(entity=Ontology.EntityType.COMPONENT, label=label,)
        self.space_auto_registry()

        self.systemic_semantic_state: SystemicSemanticState = SystemicSemanticState(
            systemic_space
        )
        self.semantic_state = self.systemic_semantic_state
        self.component_structure : SystemStructure = SystemStructure(systemic_space = systemic_space)
        self.system_state : SystemState = SystemState(self.systemic_space)
        self.processor : SystemProcessor = SystemProcessor(self.systemic_space)
        self.processes : dict[UUID, Process] = {} # Gestionar para que el sistema establezca el orden entre los procesos de sus componentes y los declarados propios

        self.system : Optional[System] = System(systemic_space = systemic_space) if is_system else None

    def category_parameter_targets(
        self,
        target_name: str,
        component_scope: str,
    ) -> list[tuple[set[str], Callable[[Any], None]]]:
        targets = self.system_state.category_parameter_targets(
            target_name,
            component_scope,
        )
        targets.extend(
            self.systemic_semantic_state.category_parameter_targets(
                target_name,
                component_scope,
            )
        )
        return targets

    def category_validate_instance(
        self,
        instance: Component,
        constraints: Mapping[str, CategoryConstraint],
        validator: CategoryCompositionValidator,
    ) -> None:
        validator.validate_state(
            self.system_state,
            instance.system_state,
            constraints,
        )
        validator.validate_collection(
            self.systemic_semantic_state.properties,
            instance.systemic_semantic_state.properties,
            "semantic_properties",
            constraints,
        )
        for name, expected_property in self.systemic_semantic_state.properties.items():
            actual_property = instance.systemic_semantic_state.properties.get(name)
            if (
                actual_property is not None
                and expected_property.value_type != actual_property.value_type
            ):
                raise TypeError(
                    f"El tipo de la propiedad semántica '{name}' no coincide con la categoría."
                )
        validator.validate_collection(
            self.processor.ports,
            instance.processor.ports,
            "processor_ports",
            constraints,
        )
        validator.validate_processes(
            self.processes,
            instance.processes,
            constraints,
        )
        validator.validate_structure(
            self.component_structure,
            instance.component_structure,
            constraints,
        )

    @classmethod
    def from_category(
        cls,
        category: SystemicCategory,
        systemic_space: Optional[SystemicSpace] = None,
        label: Optional[str] = None,
        parameters: Optional[Mapping[str, Any]] = None,
    ) -> Component:
        instance = category.instantiate(systemic_space, parameters)
        if not isinstance(instance, cls):
            raise TypeError("La categoría no describe un Component.")
        if label is not None:
            instance.identificator.label = label
        return instance

class SystemRelation(Entity):

    def __init__(
        self,
        systemic_space: SystemicSpace,
        source_id: UUID,
        target_id: UUID,
        label: Optional[str] = None,
    ) -> None:
        
        super().__init__(systemic_space=systemic_space)

        source = systemic_space.get(source_id)
        target = systemic_space.get(target_id)
        
        if not isinstance(source, Entity) or not isinstance(target, Entity):
            raise KeyError("Los extremos de una relación deben existir en SystemicSpace.")
        
        self.identificator = Identification(
            entity=Ontology.EntityType.SYSTEM_RELATION,
            label=label,
        )
        self.source_id = source_id
        self.target_id = target_id
        self.space_auto_registry()

class SystemStructure(Entity):

    def __init__(self, systemic_space : SystemicSpace) -> None:

        super().__init__(systemic_space = systemic_space)
        self.identificator : Identification = Identification(entity = Ontology.EntityType.SYSTEM_STRUCTURE)
        self.space_auto_registry()

        self.system_id: Optional[UUID] = None
        self.nodes: dict[UUID, Entity] = {}
        self.components : dict[UUID, Component] = {}
        self.relations: dict[UUID, SystemRelation] = {}
        self.topology : nx.MultiDiGraph = nx.MultiDiGraph()

    def category_topology_signature(
        self,
    ) -> tuple[tuple[Any, ...], tuple[Any, ...]]:
        node_signatures = {
            identifier: (type(entity).__name__, self._category_name(entity))
            for identifier, entity in self.nodes.items()
        }
        nodes = tuple(sorted(node_signatures.values()))
        relations = tuple(sorted(
            (
                type(relation).__name__,
                node_signatures.get(relation.source_id),
                node_signatures.get(relation.target_id),
                relation.identificator.label,
            )
            for relation in self.relations.values()
        ))
        return nodes, relations

    @staticmethod
    def _category_name(entity: Any) -> str:
        identification = getattr(entity, "identificator", None)
        return (
            getattr(entity, "name", None)
            or getattr(identification, "label", None)
            or type(entity).__name__
        )

    def bind_to_system(self, system_id: UUID) -> None:
        system = self.systemic_space.get(system_id)
        if not isinstance(system, System):
            raise KeyError("El ID indicado no corresponde a un System.")
        if self.system_id not in (None, system_id):
            raise ValueError("SystemStructure ya pertenece a otro System.")
        if system.systemic_space is not self.systemic_space:
            raise ValueError("SystemStructure y System deben compartir SystemicSpace.")
        self.system_id = system_id

    def add_node(self, entity_id: UUID) -> None:
        entity = self.systemic_space.get(entity_id)
        if not isinstance(entity, Entity):
            raise KeyError("El ID no corresponde a una entidad de SystemicSpace.")
        if entity.systemic_space is not self.systemic_space:
            raise ValueError("El nodo debe pertenecer al mismo SystemicSpace.")
        if entity_id in self.nodes:
            return
        self.nodes[entity_id] = entity
        self.topology.add_node(entity_id)
        if isinstance(entity, Component):
            self.components[entity_id] = entity
            if self.system_id is not None:
                system = self.systemic_space.get(self.system_id)
                if isinstance(system, System):
                    system._attach_history_state(entity.system_state)

    def add_component(self, component : UUID) -> None:
        if not isinstance(self.systemic_space.get(component), Component):
            raise KeyError("The id does not match a Component in the systemic space.")
        self.add_node(component)

    def add_relation(self, relation_id: UUID) -> None:
        relation = self.systemic_space.get(relation_id)
        if not isinstance(relation, SystemRelation):
            raise KeyError("El ID no corresponde a una SystemRelation.")
        if relation.systemic_space is not self.systemic_space:
            raise ValueError("La relación debe pertenecer al mismo SystemicSpace.")
        if relation.source_id not in self.nodes or relation.target_id not in self.nodes:
            raise ValueError("Los dos extremos deben estar suscritos a SystemStructure.")
        if relation_id in self.relations:
            return
        self.relations[relation_id] = relation
        self.topology.add_edge(
            relation.source_id,
            relation.target_id,
            key=relation_id,
            relation_id=relation_id,
        )

    def remove_relation(self, relation_id: UUID) -> None:
        relation = self.relations.pop(relation_id, None)
        if relation is None:
            raise KeyError("La relación no pertenece a SystemStructure.")
        self.topology.remove_edge(
            relation.source_id,
            relation.target_id,
            key=relation_id,
        )

    def remove_node(self, entity_id: UUID) -> None:
        if entity_id not in self.nodes:
            raise KeyError("El nodo no pertenece a SystemStructure.")
        incident_relations = tuple(
            relation_id
            for relation_id, relation in self.relations.items()
            if entity_id in (relation.source_id, relation.target_id)
        )
        for relation_id in incident_relations:
            self.remove_relation(relation_id)
        del self.nodes[entity_id]
        self.components.pop(entity_id, None)
        self.topology.remove_node(entity_id)

    def has_path(self, source_id: UUID, target_id: UUID) -> bool:
        if source_id not in self.nodes or target_id not in self.nodes:
            raise KeyError("Los extremos de la consulta deben pertenecer a SystemStructure.")
        return nx.has_path(self.topology, source_id, target_id)

    def relations_between(
        self,
        source_id: UUID,
        target_id: UUID,
    ) -> tuple[SystemRelation, ...]:
        if source_id not in self.nodes or target_id not in self.nodes:
            raise KeyError("Los extremos de la consulta deben pertenecer a SystemStructure.")
        relation_ids = self.topology.get_edge_data(source_id, target_id, default={})
        return tuple(self.relations[edge["relation_id"]] for edge in relation_ids.values())

class StateMappingRelation(SystemRelation):

    def __init__(
        self,
        systemic_space: SystemicSpace,
        source_component_id: UUID,
        source_element_id: UUID,
        target_component_id: UUID,
        target_element_id: UUID,
        transform: Callable[..., Any],
        input_constraints: Optional[ValueConstraints] = None,
        output_constraints: Optional[ValueConstraints] = None,
        label: Optional[str] = None,
    ) -> None:
        source_component = systemic_space.get(source_component_id)
        target_component = systemic_space.get(target_component_id)
        if not isinstance(source_component, Component):
            raise TypeError("El origen del acoplamiento debe ser un Component.")
        if not isinstance(target_component, Component):
            raise TypeError("El destino del acoplamiento debe ser un Component.")
        if source_component is target_component:
            raise ValueError("El acoplamiento debe conectar dos Components distintos.")
        source_element = source_component.system_state.elements.get(source_element_id)
        target_element = target_component.system_state.elements.get(target_element_id)
        if not isinstance(source_element, (VariableElement, DiscreteStateElement)):
            raise TypeError("El origen debe ser un elemento escalar de estado.")
        if not isinstance(target_element, (VariableElement, DiscreteStateElement)):
            raise TypeError("El destino debe ser un elemento escalar de estado.")
        if not callable(transform):
            raise TypeError("transform debe ser una función escalar invocable.")
        if input_constraints is not None and not isinstance(
            source_element, VariableElement
        ):
            raise TypeError("input_constraints solo aplica a variables numéricas.")
        if output_constraints is not None and not isinstance(
            target_element, VariableElement
        ):
            raise TypeError("output_constraints solo aplica a variables numéricas.")
        if input_constraints is not None and not isinstance(
            input_constraints, ValueConstraints
        ):
            raise TypeError("input_constraints debe ser ValueConstraints.")
        if output_constraints is not None and not isinstance(
            output_constraints, ValueConstraints
        ):
            raise TypeError("output_constraints debe ser ValueConstraints.")

        super().__init__(
            systemic_space,
            source_component_id,
            target_component_id,
            label,
        )
        self.identificator.entity = Ontology.EntityType.STATE_COUPLING_RELATION
        self.source_element_id = source_element_id
        self.target_element_id = target_element_id
        self.transform: Callable[..., Any] = transform
        self.input_constraints = input_constraints or (
            source_element.constraints
            if isinstance(source_element, VariableElement)
            else None
        )
        self.output_constraints = output_constraints or (
            target_element.constraints
            if isinstance(target_element, VariableElement)
            else None
        )

    def evaluate(self, source_value: Any = None) -> StateValue:
        source_component = self.systemic_space.get(self.source_id)
        target_component = self.systemic_space.get(self.target_id)
        if not isinstance(source_component, Component) or not isinstance(
            target_component, Component
        ):
            raise TypeError("Los extremos del acoplamiento deben seguir siendo Components.")

        source_state = source_component.system_state
        target_state = target_component.system_state
        source_element = source_state.elements.get(self.source_element_id)
        target_element = target_state.elements.get(self.target_element_id)
        if source_value is None:
            if isinstance(source_element, VariableElement):
                source_value = source_state.read_value(self.source_element_id)
            elif isinstance(source_element, DiscreteStateElement):
                source_value = source_state.read_discrete_value(self.source_element_id)
            else:
                raise TypeError("El elemento fuente dejó de ser un estado escalar.")
        if isinstance(source_element, VariableElement):
            if isinstance(source_value, (str, bool, Enum)) or not isinstance(
                source_value, (int, float, np.number)
            ):
                raise TypeError("El origen numérico requiere un valor numérico.")
            if self.input_constraints is None:
                raise RuntimeError("Faltan restricciones para el elemento numérico.")
            validated_source = self.input_constraints.validate(
                float(source_value),
                "Valor de entrada del acoplamiento",
            )
            if isinstance(validated_source, np.ndarray):
                if validated_source.ndim != 0:
                    raise TypeError("El origen del acoplamiento debe ser escalar.")
                validated_source = validated_source.item()
            if isinstance(validated_source, (bool, str, Enum)) or not isinstance(
                validated_source, (int, float, np.number)
            ):
                raise TypeError("El origen del acoplamiento debe ser numérico.")
            source_value = float(validated_source)
        elif isinstance(source_element, DiscreteStateElement):
            if not isinstance(source_value, (str, int, bool, Enum)):
                raise TypeError("El origen categórico requiere un valor discreto.")
            source_value = source_element.validate_value(source_value)
        else:
            raise TypeError("El elemento fuente dejó de ser un estado escalar.")
        transformed_value = self.transform(source_value)
        if isinstance(target_element, VariableElement):
            if isinstance(transformed_value, (str, bool, Enum)) or not isinstance(
                transformed_value, (int, float, np.number)
            ):
                raise TypeError("El destino numérico requiere un valor numérico.")
            if self.output_constraints is None:
                raise RuntimeError("Faltan restricciones para el elemento destino.")
            validated_value = self.output_constraints.validate(
                float(transformed_value),
                f"Variable '{target_element.name}'",
            )
            if isinstance(validated_value, np.ndarray):
                if validated_value.ndim != 0:
                    raise TypeError("El acoplamiento debe producir un escalar numérico.")
                validated_value = validated_value.item()
            if isinstance(validated_value, (bool, str, Enum)) or not isinstance(
                validated_value, (int, float, np.number)
            ):
                raise TypeError("El acoplamiento debe producir un escalar numérico.")
            return float(validated_value)
        if isinstance(target_element, DiscreteStateElement):
            if not isinstance(transformed_value, (str, int, bool, Enum)):
                raise TypeError("El destino categórico requiere un valor discreto.")
            return target_element.validate_value(transformed_value)
        raise TypeError("El elemento destino dejó de ser un estado escalar.")

    def apply(self) -> StateValue:
        value = self.evaluate()
        source_component = self.systemic_space.get(self.source_id)
        target_component = self.systemic_space.get(self.target_id)
        if not isinstance(source_component, Component) or not isinstance(
            target_component, Component
        ):
            raise TypeError("Los extremos del acoplamiento deben ser Components.")
        target_component.system_state._commit_state_updates(
            {self.target_element_id: value}
        )
        return value

class StateCouplingRelation(StateMappingRelation):
    def __init__(
        self,
        systemic_space: SystemicSpace,
        source_component_id: UUID,
        source_element_id: UUID,
        target_component_id: UUID,
        target_element_id: UUID,
        transform: Callable[[float], float],
        input_constraints: Optional[ValueConstraints] = None,
        output_constraints: Optional[ValueConstraints] = None,
        label: Optional[str] = None,
    ) -> None:
        source = systemic_space.get(source_component_id)
        target = systemic_space.get(target_component_id)
        if not isinstance(source, Component) or not isinstance(target, Component):
            raise TypeError("Los extremos del acoplamiento deben ser Components.")
        if not isinstance(source.system_state.elements.get(source_element_id), VariableElement):
            raise TypeError("El origen debe ser una VariableElement.")
        if not isinstance(target.system_state.elements.get(target_element_id), VariableElement):
            raise TypeError("El destino debe ser una VariableElement.")
        super().__init__(
            systemic_space,
            source_component_id,
            source_element_id,
            target_component_id,
            target_element_id,
            transform,
            input_constraints,
            output_constraints,
            label,
        )

    def evaluate(self, source_value: Optional[float] = None) -> float:
        value = super().evaluate(source_value)
        if isinstance(value, bool) or not isinstance(value, (int, float, np.number)):
            raise TypeError("StateCouplingRelation debe producir un valor numérico.")
        return float(value)

    def apply(self) -> float:
        value = super().apply()
        if isinstance(value, bool) or not isinstance(value, (int, float, np.number)):
            raise TypeError("StateCouplingRelation debe producir un valor numérico.")
        return float(value)

class CategoricalStateCouplingRelation(StateMappingRelation):
    def __init__(
        self,
        systemic_space: SystemicSpace,
        source_component_id: UUID,
        source_element_id: UUID,
        target_component_id: UUID,
        target_element_id: UUID,
        transform: Callable[[DiscreteValue], DiscreteValue],
        label: Optional[str] = None,
    ) -> None:
        source = systemic_space.get(source_component_id)
        target = systemic_space.get(target_component_id)
        if not isinstance(source, Component) or not isinstance(target, Component):
            raise TypeError("Los extremos del acoplamiento deben ser Components.")
        if not isinstance(
            source.system_state.elements.get(source_element_id),
            DiscreteStateElement,
        ):
            raise TypeError("El origen debe ser un DiscreteStateElement.")
        if not isinstance(
            target.system_state.elements.get(target_element_id),
            DiscreteStateElement,
        ):
            raise TypeError("El destino debe ser un DiscreteStateElement.")
        super().__init__(
            systemic_space,
            source_component_id,
            source_element_id,
            target_component_id,
            target_element_id,
            transform,
            label=label,
        )

    def evaluate(
        self,
        source_value: Optional[DiscreteValue] = None,
    ) -> DiscreteValue:
        value = super().evaluate(source_value)
        if not isinstance(value, (str, int, bool, Enum)):
            raise TypeError("El acoplamiento categórico debe producir un valor discreto.")
        return value

    def apply(self) -> DiscreteValue:
        value = super().apply()
        if not isinstance(value, (str, int, bool, Enum)):
            raise TypeError("El acoplamiento categórico debe producir un valor discreto.")
        return value

class StateCouplingStructure(SystemStructure):

    def __init__(self, systemic_space: SystemicSpace) -> None:
        super().__init__(systemic_space)
        self.identificator.entity = Ontology.EntityType.STATE_COUPLING_STRUCTURE

    def add_relation(self, relation_id: UUID) -> None:
        relation = self.systemic_space.get(relation_id)
        if not isinstance(relation, StateMappingRelation):
            raise TypeError(
                "StateCouplingStructure solo admite relaciones de mapeo de estado."
            )
        super().add_relation(relation_id)

    def apply_relation(self, relation_id: UUID) -> StateValue:
        relation = self.relations.get(relation_id)
        if not isinstance(relation, StateMappingRelation):
            raise KeyError("El acoplamiento no pertenece a esta estructura.")
        return relation.apply()

    def propagate(
        self,
        max_iterations: int = 100,
        atol: float = 1e-10,
        rtol: float = 1e-8,
    ) -> None:
        """Propagate acyclic mappings in order and cyclic mappings to a fixed point."""
        if (
            isinstance(max_iterations, bool)
            or not isinstance(max_iterations, int)
            or max_iterations < 1
        ):
            raise ValueError("max_iterations debe ser un entero positivo.")
        if any(
            isinstance(value, bool)
            or not isinstance(value, (int, float, np.number))
            or not np.isfinite(value)
            or value < 0
            for value in (atol, rtol)
        ):
            raise ValueError("atol y rtol deben ser finitos y no negativos.")
        try:
            ordered_nodes = tuple(nx.topological_sort(self.topology))
        except nx.NetworkXUnfeasible:
            self._propagate_cyclic(max_iterations, atol, rtol)
            return

        for source_id in ordered_nodes:
            for target_id in self.topology.successors(source_id):
                for edge in self.topology[source_id][target_id].values():
                    self.apply_relation(edge["relation_id"])

    def _propagate_cyclic(
        self,
        max_iterations: int,
        atol: float,
        rtol: float,
    ) -> None:
        relations = tuple(
            relation
            for relation in self.relations.values()
            if isinstance(relation, StateMappingRelation)
        )
        target_keys = [
            (relation.target_id, relation.target_element_id)
            for relation in relations
        ]
        if len(target_keys) != len(set(target_keys)):
            raise ValueError(
                "La propagación cíclica requiere una sola relación escritora "
                "por elemento destino."
            )

        values: dict[tuple[UUID, UUID], StateValue] = {}
        for relation in relations:
            for component_id, element_id in (
                (relation.source_id, relation.source_element_id),
                (relation.target_id, relation.target_element_id),
            ):
                component = self.systemic_space.get(component_id)
                if not isinstance(component, Component):
                    raise TypeError("Los extremos del acoplamiento deben ser Components.")
                element = component.system_state.elements.get(element_id)
                if isinstance(element, VariableElement):
                    value: StateValue = component.system_state.read_value(element_id)
                elif isinstance(element, DiscreteStateElement):
                    value = component.system_state.read_discrete_value(element_id)
                else:
                    raise TypeError("Cada relación debe conectar estados escalares.")
                values[(component_id, element_id)] = value

        converged = False
        for _ in range(max_iterations):
            next_values = dict(values)
            for relation in relations:
                source_key = (relation.source_id, relation.source_element_id)
                target_key = (relation.target_id, relation.target_element_id)
                next_values[target_key] = relation.evaluate(values[source_key])

            converged = True
            for key, next_value in next_values.items():
                previous_value = values[key]
                if (
                    isinstance(previous_value, (int, float, np.number))
                    and not isinstance(previous_value, bool)
                    and isinstance(next_value, (int, float, np.number))
                    and not isinstance(next_value, bool)
                ):
                    if not np.isclose(
                        float(previous_value),
                        float(next_value),
                        atol=atol,
                        rtol=rtol,
                    ):
                        converged = False
                        break
                elif previous_value != next_value:
                    converged = False
                    break
            values = next_values
            if converged:
                break

        if not converged:
            raise RuntimeError(
                f"La propagación cíclica no convergió en {max_iterations} iteraciones."
            )

        updates_by_state: dict[SystemState, dict[UUID, StateValue]] = {}
        for (component_id, element_id), value in values.items():
            component = self.systemic_space.get(component_id)
            if not isinstance(component, Component):
                raise TypeError("Los extremos del acoplamiento deben ser Components.")
            updates_by_state.setdefault(component.system_state, {})[element_id] = value
        validated_updates = {
            state: state.validate_state_updates(updates)
            for state, updates in updates_by_state.items()
        }
        for state, updates in validated_updates.items():
            state._commit_state_updates(updates)

class FlowBusRelation(SystemRelation):

    def __init__(
        self,
        systemic_space: SystemicSpace,
        source_id: UUID,
        target_id: UUID,
        port_id: Optional[UUID] = None,
        label: Optional[str] = None,
    ) -> None:
        source = systemic_space.get(source_id)
        target = systemic_space.get(target_id)
        supported_endpoints = (Component, System, SystemProcessor)
        if not isinstance(source, supported_endpoints):
            raise TypeError(
                "El origen del flujo debe ser Component, System o SystemProcessor."
            )
        if not isinstance(target, supported_endpoints):
            raise TypeError(
                "El destino del flujo debe ser Component, System o SystemProcessor."
            )
        if port_id is not None and not isinstance(systemic_space.get(port_id), Port):
            raise KeyError("port_id debe referir a un Port del SystemicSpace.")

        super().__init__(systemic_space, source_id, target_id, label)
        self.identificator.entity = Ontology.EntityType.FLOW_BUS_RELATION
        self.port_id = port_id

class FlowBusStructure(SystemStructure):

    def __init__(self, systemic_space: SystemicSpace) -> None:
        super().__init__(systemic_space)
        self.identificator.entity = Ontology.EntityType.FLOW_BUS_STRUCTURE

    def add_relation(self, relation_id: UUID) -> None:
        relation = self.systemic_space.get(relation_id)
        if not isinstance(relation, FlowBusRelation):
            raise TypeError("FlowBusStructure solo admite FlowBusRelation.")
        if relation.port_id is not None:
            port = self.systemic_space.get(relation.port_id)
            if not isinstance(port, Port):
                raise KeyError("El Port de FlowBusRelation dejó de existir.")
            source = self.systemic_space.get(relation.source_id)
            if isinstance(source, SystemProcessor) and relation.port_id not in source.ports:
                raise ValueError("El Port debe pertenecer al processor de origen.")
            if isinstance(self.systemic_space.get(relation.target_id), SystemProcessor):
                if port.destination_processor != relation.target_id:
                    raise ValueError(
                        "El destino de la relación debe coincidir con el destino del Port."
                    )
        super().add_relation(relation_id)

    def ports_between(
        self,
        source_id: UUID,
        target_id: UUID,
    ) -> tuple[Port, ...]:
        relations = self.relations_between(source_id, target_id)
        ports = []
        for relation in relations:
            if not isinstance(relation, FlowBusRelation) or relation.port_id is None:
                continue
            port = self.systemic_space.get(relation.port_id)
            if not isinstance(port, Port):
                raise KeyError("El Port asociado a la relación dejó de existir.")
            ports.append(port)
        return tuple(ports)

    def advance(self, duration: float, now: float = 0.0) -> dict[UUID, float]:
        """Transfer all continuous flows simultaneously, conserving each quantity."""
        if isinstance(duration, bool) or not isinstance(
            duration, (int, float, np.number)
        ):
            raise TypeError("duration debe ser numérico.")
        if isinstance(now, bool) or not isinstance(now, (int, float, np.number)):
            raise TypeError("now debe ser numérico.")
        interval = float(duration)
        simulation_time = float(now)
        if not isfinite(interval) or interval <= 0:
            raise ValueError("duration debe ser finito y positivo.")
        if not isfinite(simulation_time) or simulation_time < 0:
            raise ValueError("now debe ser finito y no negativo.")

        flow_relations = tuple(
            relation
            for relation in self.relations.values()
            if isinstance(relation, ContinuousFlowRelation)
        )
        if not flow_relations:
            return {}

        snapshots: dict[tuple[SystemState, UUID], float] = {}
        transfers: dict[UUID, float] = {}
        deltas: dict[tuple[SystemState, UUID], float] = {}
        outflows: dict[tuple[SystemState, UUID], float] = {}
        for relation in flow_relations:
            source = self.systemic_space.get(relation.source_id)
            target = self.systemic_space.get(relation.target_id)
            if not isinstance(source, SystemProcessor) or not isinstance(
                target, SystemProcessor
            ):
                raise TypeError("Los extremos del flujo continuo deben ser processors.")
            if source.system_state is None or target.system_state is None:
                raise RuntimeError("Ambos processors deben tener un SystemState vinculado.")
            source_key = (source.system_state, relation.source_element_id)
            target_key = (target.system_state, relation.target_element_id)
            for state, element_id in (source_key, target_key):
                if (state, element_id) not in snapshots:
                    snapshots[(state, element_id)] = state.read_value(element_id)

            source_value = snapshots[source_key]
            target_value = snapshots[target_key]
            if source_value < 0 or target_value < 0:
                raise ValueError("Los inventarios de flujo no pueden ser negativos.")
            rate = relation.rate
            evaluated_rate = (
                rate(simulation_time, source_value, target_value)
                if callable(rate)
                else rate
            )
            if isinstance(evaluated_rate, bool) or not isinstance(
                evaluated_rate, (int, float, np.number)
            ):
                raise TypeError("La tasa de flujo debe ser numérica.")
            if not np.isfinite(evaluated_rate) or evaluated_rate < 0:
                raise ValueError("La tasa de flujo debe ser finita y no negativa.")
            amount = float(evaluated_rate) * interval
            if not isfinite(amount):
                raise ValueError("La cantidad transferida debe ser finita.")
            transfers[relation.identificator.id] = amount
            outflows[source_key] = outflows.get(source_key, 0.0) + amount
            deltas[source_key] = deltas.get(source_key, 0.0) - amount
            deltas[target_key] = deltas.get(target_key, 0.0) + amount

        for key, amount in outflows.items():
            available = snapshots[key]
            if amount > available:
                raise ValueError(
                    "La cantidad solicitada excede el inventario disponible."
                )

        updates_by_state: dict[SystemState, dict[UUID, float]] = {}
        for (state, element_id), delta in deltas.items():
            updates_by_state.setdefault(state, {})[element_id] = (
                snapshots[(state, element_id)] + delta
            )
        validated_updates = {
            state: state.validate_values(updates)
            for state, updates in updates_by_state.items()
        }
        for state, updates in validated_updates.items():
            state._commit_validated_values(updates)
        return transfers

class ContinuousFlowRelation(FlowBusRelation):
    """Directed quantity transfer at a rate measured in quantity units per second."""

    def __init__(
        self,
        systemic_space: SystemicSpace,
        source_processor_id: UUID,
        source_element_id: UUID,
        target_processor_id: UUID,
        target_element_id: UUID,
        rate: Union[float, Callable[[float, float, float], float]],
        label: Optional[str] = None,
        port_id: Optional[UUID] = None,
    ) -> None:
        source = systemic_space.get(source_processor_id)
        target = systemic_space.get(target_processor_id)
        if not isinstance(source, SystemProcessor) or not isinstance(
            target, SystemProcessor
        ):
            raise TypeError("Un flujo continuo requiere processors como extremos.")
        if source.system_state is None or target.system_state is None:
            raise RuntimeError("Los processors requieren SystemState antes del flujo.")
        if not isinstance(source.system_state.elements.get(source_element_id), VariableElement):
            raise TypeError("El origen del flujo debe ser una variable numérica.")
        if not isinstance(target.system_state.elements.get(target_element_id), VariableElement):
            raise TypeError("El destino del flujo debe ser una variable numérica.")
        if callable(rate):
            flow_rate = rate
        elif isinstance(rate, (int, float, np.number)) and not isinstance(rate, bool):
            if not np.isfinite(rate) or rate < 0:
                raise ValueError("rate debe ser finito y no negativo.")
            flow_rate = float(rate)
        else:
            raise TypeError("rate debe ser una tasa numérica o una función de estado.")
        super().__init__(
            systemic_space,
            source_processor_id,
            target_processor_id,
            port_id=port_id,
            label=label,
        )
        self.identificator.entity = Ontology.EntityType.FLOW_BUS_RELATION
        self.source_element_id = source_element_id
        self.target_element_id = target_element_id
        self.rate = flow_rate

# ======================
# SYSTEM
# ======================

class System(Entity):

    # System Attributes
    def __init__(self, systemic_space: SystemicSpace, label: Optional[str] = None,) -> None:

        super().__init__(systemic_space)
        self.identificator: Identification = Identification(label=label or "System", entity=Ontology.EntityType.SYSTEM,)
        self.space_auto_registry()

        self.structures : dict[UUID, SystemStructure] = {}
        self.states : dict[UUID, SystemState] = {}
        self.processors : dict[UUID, SystemProcessor] = {}
        self.processes = ProcessManager(self)

        self.SYSTEMIC_ATRIBUTES : dict[Any, Any] = {
            SystemStructure: self.structures,
            SystemState: self.states,
            SystemProcessor: self.processors,
            Process: self.processes,
        }

    def category_parameter_targets(
        self,
        target_name: str,
        scope: str = "system",
    ) -> list[tuple[set[str], Callable[[Any], None]]]:
        targets: list[tuple[set[str], Callable[[Any], None]]] = []
        for state in self.states.values():
            targets.extend(
                state.category_parameter_targets(target_name, "state")
            )
        for component in self.category_components().values():
            component_scope = (
                f"components.{component.identificator.label or 'Component'}"
            )
            targets.extend(
                component.category_parameter_targets(
                    target_name,
                    component_scope,
                )
            )
        return targets

    def category_components(self) -> dict[UUID, Component]:
        components: dict[UUID, Component] = {}
        for structure in self.structures.values():
            components.update(structure.components)
        return components

    def category_validate_instance(
        self,
        instance: System,
        constraints: Mapping[str, CategoryConstraint],
        validator: CategoryCompositionValidator,
    ) -> None:
        validator.validate_collection(
            self.structures,
            instance.structures,
            "structures",
            constraints,
        )
        validator.validate_collection(
            self.states,
            instance.states,
            "states",
            constraints,
        )
        validator.validate_collection(
            self.processors,
            instance.processors,
            "processors",
            constraints,
        )
        unmatched_processors = list(instance.processors.values())
        for expected_processor in self.processors.values():
            actual_processor = next(
                (
                    processor
                    for processor in unmatched_processors
                    if type(processor) is type(expected_processor)
                    and validator.category_name(processor)
                    == validator.category_name(expected_processor)
                ),
                None,
            )
            if actual_processor is None:
                continue
            unmatched_processors.remove(actual_processor)
            validator.validate_processor(
                expected_processor,
                actual_processor,
                constraints,
            )
        validator.validate_processes(
            self.processes,
            instance.processes,
            constraints,
        )
        for expected_state, actual_state in zip(
            self.states.values(),
            instance.states.values(),
        ):
            validator.validate_state(
                expected_state,
                actual_state,
                constraints,
            )
        unmatched_structures = list(instance.structures.values())
        for expected_structure in self.structures.values():
            actual_structure = next(
                (
                    structure
                    for structure in unmatched_structures
                    if type(structure) is type(expected_structure)
                    and validator.category_name(structure)
                    == validator.category_name(expected_structure)
                ),
                None,
            )
            if actual_structure is None:
                continue
            unmatched_structures.remove(actual_structure)
            validator.validate_structure(
                expected_structure,
                actual_structure,
                constraints,
            )
        template_components = self.category_components()
        instance_components = instance.category_components()
        validator.validate_collection(
            template_components,
            instance_components,
            "components",
            constraints,
        )
        unmatched_components = list(instance_components.values())
        for template_component in template_components.values():
            actual_component = next(
                (
                    component
                    for component in unmatched_components
                    if validator.category_name(component)
                    == validator.category_name(template_component)
                    and type(component) is type(template_component)
                ),
                None,
            )
            if actual_component is None:
                continue
            unmatched_components.remove(actual_component)
            template_component.category_validate_instance(
                actual_component,
                constraints,
                validator,
            )

    @classmethod
    def from_category(
        cls,
        category: SystemicCategory,
        systemic_space: Optional[SystemicSpace] = None,
        label: Optional[str] = None,
        parameters: Optional[Mapping[str, Any]] = None,
    ) -> System:
        instance = category.instantiate(systemic_space, parameters)
        if not isinstance(instance, cls):
            raise TypeError("La categoría no describe un System.")
        if label is not None:
            instance.identificator.label = label
        return instance

    def suscribe_systemic_description(self, description : UUID) -> None:
        description_entity = self.systemic_space.get(description)
        if description_entity is None:
            raise KeyError("La entidad no existe en el SystemicSpace.")
        description_type = type(description_entity)
        description_funnel = next((self.SYSTEMIC_ATRIBUTES[entity_type] for entity_type in description_type.__mro__ if entity_type in self.SYSTEMIC_ATRIBUTES), None,)
        if description_funnel is None:
            raise TypeError(f"{description_type.__name__} no es una descripción de System.")
        if isinstance(description_entity, SystemStructure):
            description_entity.bind_to_system(self.identificator.id)
        description_funnel[description] = description_entity
        if isinstance(description_entity, SystemProcessor):
            description_entity.system_id = self.identificator.id
        self.processes.description_subscribed(description_entity)
    
# ==========================
# SYSTEMS SPACES
# ==========================

@dataclass
class Source:

    category : dict[UUID, SystemicCategory] = field(default_factory = dict)

    semantic_state : dict[UUID, SystemicSemanticState] = field(default_factory = dict)

    state_element : dict[UUID, StateElement] = field(default_factory = dict)
    variable_element : dict[UUID, VariableElement] = field(default_factory= dict)
    expression_element : dict[UUID, DependentExpressionElement] = field(default_factory = dict)
    system_state : dict[UUID, SystemState] = field(default_factory = dict)
        
    process: dict[UUID, Process] = field(default_factory=dict)
    process_value: dict[UUID, ProcessValueRef] = field(default_factory=dict)
    process_expression: dict[UUID, ProcessExpression] = field(default_factory=dict)
    process_condition: dict[UUID, ProcessCondition] = field(default_factory=dict)
    process_trigger: dict[UUID, ProcessTrigger] = field(default_factory=dict)
    process_action: dict[UUID, ProcessAction] = field(default_factory=dict)

    system_structure : dict[UUID, SystemStructure] = field(default_factory = dict)
    system_relation: dict[UUID, SystemRelation] = field(default_factory=dict)
    
    token : dict[UUID, Token] = field(default_factory = dict)
    port : dict[UUID, Port] = field(default_factory = dict)
    system_processor : dict[UUID, SystemProcessor] = field(default_factory = dict)

    component : dict[UUID, Component] = field(default_factory = dict)
    system : dict[UUID, System] = field(default_factory = dict)

    def funnel(self, entity: Entity) -> dict[UUID, Any]:

        destinations: dict[type, dict[UUID, Any]] = {

            SystemicCategory : self.category,
            SystemicSemanticState : self.semantic_state,
            StateElement: self.state_element,
            VariableElement : self.variable_element,
            DependentExpressionElement : self.expression_element,
            Process: self.process,
            ProcessValueRef: self.process_value,
            ProcessExpression: self.process_expression,
            ProcessCondition: self.process_condition,
            ProcessTrigger: self.process_trigger,
            ProcessAction: self.process_action,

            SystemState: self.system_state,
            SystemStructure: self.system_structure,
            SystemRelation: self.system_relation,
            SystemProcessor: self.system_processor,
            Token : self.token,
            Port : self.port,

            Component: self.component, 
            System: self.system,
        }
    
        entity_type = type(entity)
    
        try:
            return destinations[entity_type]
        except KeyError:
            for base_type in entity_type.__mro__[1:]:
                if base_type in destinations:
                    return destinations[base_type]
            raise TypeError(
                f"No existe un diccionario en SpaceSource para "
                f"{entity_type.__name__}."
            ) from None    

class SystemicSpace:

    def __init__(self):

        self.identificator : Identification = Identification(entity = Ontology.EntityType.SPACE)
        self.source = Source()

    def create(self, ID : UUID , entity : Entity) -> None:
        destination = self.source.funnel(entity)
        destination[ID] = entity

    def get(self, ID : UUID) -> Any:
        for entity_dict in vars(self.source).values():
            if ID in entity_dict:
                return entity_dict[ID]
        return None

    def update(self, ID : UUID, identificator: Identification) -> None:
        for entity_dict in vars(self.source).values():
            if ID in entity_dict:
                entity_dict[ID].identificator = identificator
                return   
    
    def delete(self, ID : UUID) -> None:
        for entity_dict in vars(self.source).values():
            if ID in entity_dict:
                del entity_dict[ID]
                return
        raise KeyError(f"Entity with ID {ID} in any source")


# ======================================
# SYSTEMS TEST ZONE
# ======================================

