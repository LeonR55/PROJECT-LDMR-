from __future__ import annotations

from abc import ABC, abstractmethod
from collections import defaultdict
from dataclasses import dataclass, field
from enum import Enum, auto
from heapq import heappop, heappush
from types import MappingProxyType
from typing import (
    Any,
    Callable,
    Iterable,
    Mapping,
    MutableMapping,
    Optional,
    Protocol,
    Sequence,
    runtime_checkable,
)
from uuid import UUID, uuid4


class ConditionalOperators(Enum):
    EQ = auto()
    NEQ = auto()
    LT = auto()
    LTE = auto()
    GT = auto()
    GTE = auto()


class LogicalOperators(Enum):
    AND = auto()
    OR = auto()
    NOT = auto()


class TemporalOperators(Enum):
    ALWAYS = auto()
    EVENTUALLY = auto()
    UNTIL = auto()
    NEXT = auto()


class ValueType(Enum):
    SCALAR = auto()
    DISCRETE = auto()


@dataclass(frozen=True)
class Reference:
    """Direccion opaca usada por el grafo y por los cambios."""

    domain: Any
    scope: Any
    key: Any
    owner: Any = None

    def as_tuple(self) -> tuple[Any, ...]:
        return (self.domain, self.scope, self.key, self.owner)


@dataclass(frozen=True)
class ValueSpec:
    value_type: ValueType = ValueType.SCALAR
    nullable: bool = False
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(self, "metadata", MappingProxyType(dict(self.metadata)))


class Node(ABC):
    def __init__(self, deps: Iterable[UUID] = ()) -> None:
        self.node_id: UUID = uuid4()
        self.deps: tuple[UUID, ...] = tuple(deps)

    def validate_deps(self, available: Mapping[UUID, "Node"]) -> None:
        missing = [dep for dep in self.deps if dep not in available]
        if missing:
            raise KeyError(
                f"El nodo {self.node_id} depende de nodos inexistentes: "
                f"{', '.join(str(dep) for dep in missing)}"
            )


class ReadNode(Node):
    """Lectura pura de una direccion sobre una vista versionada."""

    def __init__(
        self,
        reference: Reference,
        spec: Optional[ValueSpec] = None,
        deps: Iterable[UUID] = (),
    ) -> None:
        super().__init__(deps=deps)
        self.reference = reference
        self.spec = spec

    def read(self, snapshot: "Snapshot") -> Any:
        return snapshot.read(self.reference)


class ExprNode(Node):
    """Expansion pura memoizable."""

    def __init__(
        self,
        operation: Callable[..., Any],
        args: Iterable[UUID],
        spec: Optional[ValueSpec] = None,
    ) -> None:
        arg_ids = tuple(args)
        super().__init__(deps=arg_ids)
        self.operation = operation
        self.args = arg_ids
        self.spec = spec

    def evaluate(self, *values: Any) -> Any:
        return self.operation(*values)


class GuardNode(Node):
    """Predicado booleano puro."""

    def __init__(
        self,
        predicate: Callable[..., bool],
        args: Iterable[UUID],
        spec: Optional[ValueSpec] = None,
    ) -> None:
        arg_ids = tuple(args)
        super().__init__(deps=arg_ids)
        self.predicate = predicate
        self.args = arg_ids
        self.spec = spec

    def evaluate(self, *values: Any) -> bool:
        result = self.predicate(*values)
        if not isinstance(result, (bool, int)):
            raise TypeError("Una GuardNode debe devolver un valor booleano.")
        return bool(result)


@dataclass(frozen=True)
class Snapshot:
    """Vista inmutable y versionada usada solo para lectura."""

    version: int
    data: Mapping[Reference, Any]

    def __post_init__(self) -> None:
        if isinstance(self.version, bool) or not isinstance(self.version, int):
            raise TypeError("Snapshot.version debe ser un entero.")
        if self.version < 0:
            raise ValueError("Snapshot.version no puede ser negativa.")
        frozen: dict[Reference, Any] = dict(self.data)
        object.__setattr__(self, "data", MappingProxyType(frozen))

    def read(self, reference: Reference) -> Any:
        try:
            return self.data[reference]
        except KeyError:
            raise KeyError(f"No existe la referencia {reference.as_tuple()}.") from None

    def __getitem__(self, reference: Reference) -> Any:
        return self.read(reference)


class ProgramGraph:
    """DAG validado con evaluacion memoizada por version."""

    def __init__(
        self,
        nodes: Optional[Mapping[UUID, Node]] = None,
        topo_order: Optional[Iterable[UUID]] = None,
        cache: Optional[MutableMapping[tuple[UUID, int], Any]] = None,
    ) -> None:
        self.nodes: dict[UUID, Node] = dict(nodes or {})
        self.cache: dict[tuple[UUID, int], Any] = (
            dict(cache) if cache is not None else {}
        )
        self.topo_order: tuple[UUID, ...]

        if topo_order is not None:
            requested = tuple(topo_order)
            if set(requested) != set(self.nodes):
                raise ValueError("topo_order debe contener exactamente todos los nodos.")
            self.topo_order = requested
        else:
            self.topo_order = self._build_topological_order()

        self.validate()

    def validate(self) -> None:
        for node in self.nodes.values():
            node.validate_deps(self.nodes)

        position = {node_id: index for index, node_id in enumerate(self.topo_order)}
        if len(position) != len(self.topo_order):
            raise ValueError("topo_order contiene identificadores duplicados.")
        for node in self.nodes.values():
            for dep in node.deps:
                if position[dep] >= position[node.node_id]:
                    raise ValueError(
                        f"El orden topologico no coloca {dep} antes que "
                        f"{node.node_id}."
                    )

    def _build_topological_order(self) -> tuple[UUID, ...]:
        indegree = {node_id: len(set(node.deps)) for node_id, node in self.nodes.items()}
        dependents: dict[UUID, list[UUID]] = defaultdict(list)
        for node_id, node in self.nodes.items():
            for dep in set(node.deps):
                if dep not in self.nodes:
                    raise KeyError(f"El nodo {node_id} depende de {dep}, que no existe.")
                dependents[dep].append(node_id)

        heap: list[tuple[str, UUID]] = []
        for node_id, degree in indegree.items():
            if degree == 0:
                heappush(heap, (str(node_id), node_id))

        order: list[UUID] = []
        while heap:
            _, node_id = heappop(heap)
            order.append(node_id)
            for dependent in dependents[node_id]:
                indegree[dependent] -= 1
                if indegree[dependent] == 0:
                    heappush(heap, (str(dependent), dependent))

        if len(order) != len(self.nodes):
            raise ValueError("ProgramGraph contiene un ciclo.")
        return tuple(order)

    def invalidate(self, version: Optional[int] = None) -> None:
        if version is None:
            self.cache.clear()
            return
        for key in tuple(self.cache):
            if key[1] == version:
                del self.cache[key]

    def evaluate(self, snapshot: Snapshot) -> dict[UUID, Any]:
        results: dict[UUID, Any] = {}
        for node_id in self.topo_order:
            cache_key = (node_id, snapshot.version)
            if cache_key in self.cache:
                results[node_id] = self.cache[cache_key]
                continue

            node = self.nodes[node_id]
            if isinstance(node, ReadNode):
                value = node.read(snapshot)
            elif isinstance(node, ExprNode):
                value = node.evaluate(*(results[dep] for dep in node.deps))
            elif isinstance(node, GuardNode):
                value = node.evaluate(*(results[dep] for dep in node.deps))
            else:
                raise TypeError(f"Tipo de nodo no soportado: {type(node).__name__}")

            results[node_id] = value
            self.cache[cache_key] = value
        return results


@dataclass(frozen=True)
class Delta:
    address: Reference
    op: str
    payload: Any

    def __post_init__(self) -> None:
        if not isinstance(self.address, Reference):
            raise TypeError("Delta.address debe ser una Reference.")
        if not isinstance(self.op, str) or not self.op.strip():
            raise ValueError("Delta.op no puede estar vacio.")


@dataclass(frozen=True)
class ChangeSet:
    base_version: int
    deltas: tuple[Delta, ...] = ()
    commands: tuple[Any, ...] = ()
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if isinstance(self.base_version, bool) or not isinstance(self.base_version, int):
            raise TypeError("ChangeSet.base_version debe ser un entero.")
        object.__setattr__(self, "deltas", tuple(self.deltas))
        object.__setattr__(self, "commands", tuple(self.commands))
        object.__setattr__(self, "metadata", MappingProxyType(dict(self.metadata)))

    def addresses(self) -> frozenset[Reference]:
        return frozenset(delta.address for delta in self.deltas)

    def detect_collisions(
        self,
        current_version: int,
        changed_addresses: Iterable[Reference] = (),
    ) -> tuple[Reference, ...]:
        if current_version != self.base_version:
            current_addresses = frozenset(changed_addresses)
            return tuple(
                address
                for address in self.addresses()
                if address in current_addresses
            )
        return ()


@dataclass(frozen=True)
class Checkpoint:
    checkpoint_id: UUID
    version: int
    payload_ref: Any
    metadata: Mapping[str, Any] = field(default_factory=dict)

    @classmethod
    def create(cls, version: int, payload_ref: Any, **metadata: Any) -> "Checkpoint":
        return cls(uuid4(), version, payload_ref, metadata)


@dataclass(frozen=True)
class PreparedTx:
    tx_id: UUID
    changeset: ChangeSet
    token_or_meta: Any

    @classmethod
    def prepare(cls, changeset: ChangeSet, token_or_meta: Any = None) -> "PreparedTx":
        return cls(uuid4(), changeset, token_or_meta)


@runtime_checkable
class SnapshotPort(Protocol):
    def current_version(self) -> int: ...

    def capture(self) -> Snapshot: ...


@runtime_checkable
class SolverPort(Protocol):
    def solve(
        self,
        law: "LawSpec",
        snapshot: Snapshot,
        dt: float,
    ) -> Mapping[Reference, Any]: ...


@runtime_checkable
class TransactionPort(Protocol):
    def prepare(self, changeset: ChangeSet) -> PreparedTx: ...

    def commit(self, prepared: PreparedTx) -> int: ...

    def rollback(self, prepared: PreparedTx) -> None: ...

    def changed_addresses(self) -> tuple[Reference, ...]: ...


class LawSpec(ABC):
    @abstractmethod
    def references(self) -> tuple[Reference, ...]:
        raise NotImplementedError

    @abstractmethod
    def step(
        self,
        snapshot: Snapshot,
        dt: float,
    ) -> Mapping[Reference, Any]:
        raise NotImplementedError


@dataclass(frozen=True)
class TriggerSpec(ABC):
    delay: float = 0.0
    priority: int = 0

    def __post_init__(self) -> None:
        if isinstance(self.delay, bool) or not isinstance(self.delay, (int, float)):
            raise TypeError("TriggerSpec.delay debe ser numerico.")
        if self.delay < 0:
            raise ValueError("TriggerSpec.delay no puede ser negativa.")

    @abstractmethod
    def active(self, snapshot: Snapshot, now: float) -> bool:
        raise NotImplementedError


@dataclass(frozen=True)
class RuleSpec:
    name: str
    guard: Callable[[Snapshot, Mapping[UUID, Any]], bool]
    deltas: tuple[Delta, ...]
    priority: int = 0
    triggers: tuple[TriggerSpec, ...] = ()
    policy: str = "replace"

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError("RuleSpec.name no puede estar vacio.")
        if self.policy not in locked_valid_policies():
            raise ValueError(
                f"Politica desconocida '{self.policy}'. "
                f"Use: {sorted(locked_valid_policies())}"
            )
        object.__setattr__(self, "deltas", tuple(self.deltas))
        object.__setattr__(self, "triggers", tuple(self.triggers))


def locked_valid_policies() -> frozenset[str]:
    return frozenset({"replace", "increment", "decrement", "append"})

#
# ############
#

class EngineKernel:
    """Evalua reglas y leyes sin mutar el estado vivo."""

    def __init__(
        self,
        graph: ProgramGraph,
        solver: Optional[SolverPort] = None,
    ) -> None:
        self.graph = graph
        self.solver = solver

    def evaluate(self, snapshot: Snapshot) -> dict[UUID, Any]:
        return self.graph.evaluate(snapshot)

    def prepare(
        self,
        snapshot: Snapshot,
        rules: Iterable[RuleSpec],
        laws: Iterable[LawSpec] = (),
        dt: float = 0.0,
        now: float = 0.0,
    ) -> ChangeSet:
        graph_values = self.evaluate(snapshot)
        deltas: list[Delta] = []

        activated_rules = []
        for rule in rules:
            triggers_active = not rule.triggers or all(
                trigger.active(snapshot, now) for trigger in rule.triggers
            )
            if triggers_active and rule.guard(snapshot, graph_values):
                activated_rules.append(rule)

        for rule in sorted(
            activated_rules,
            key=lambda item: item.priority,
            reverse=True,
        ):
            deltas.extend(rule.deltas)

        if laws:
            if self.solver is None:
                raise RuntimeError("Se requiere SolverPort para evaluar LawSpec.")
            for law in laws:
                solved = self.solver.solve(law, snapshot, dt)
                for address, payload in solved.items():
                    deltas.append(Delta(address, "set", payload))

        return ChangeSet(
            base_version=snapshot.version,
            deltas=tuple(deltas),
            metadata={"dt": dt, "now": now},
        )

class HybridCoordinator:
    """Intermediario entre el nucleo agnostico y SYPHEN."""

    def __init__(
        self,
        kernel: EngineKernel,
        snapshots: SnapshotPort,
        transactions: TransactionPort,
    ) -> None:
        self.kernel = kernel
        self.snapshots = snapshots
        self.transactions = transactions
        self._active_tx: Optional[PreparedTx] = None
        self.checkpoints: dict[UUID, Checkpoint] = {}

    def capture(self) -> Snapshot:
        return self.snapshots.capture()

    def prepare(
        self,
        snapshot: Optional[Snapshot],
        rules: Iterable[RuleSpec] = (),
        laws: Iterable[LawSpec] = (),
        dt: float = 0.0,
        now: float = 0.0,
    ) -> PreparedTx:
        current = snapshot or self.capture()
        changeset = self.kernel.prepare(
            current,
            rules=rules,
            laws=laws,
            dt=dt,
            now=now,
        )
        self._active_tx = self.transactions.prepare(changeset)
        return self._active_tx

    def commit(self, prepared: Optional[PreparedTx] = None) -> int:
        target = prepared or self._active_tx
        if target is None:
            raise RuntimeError("No hay una transaccion preparada.")
        version = self.transactions.commit(target)
        if target is self._active_tx:
            self._active_tx = None
        self.kernel.graph.invalidate()
        return version

    def rollback(self, prepared: Optional[PreparedTx] = None) -> None:
        target = prepared or self._active_tx
        if target is None:
            raise RuntimeError("No hay una transaccion preparada.")
        self.transactions.rollback(target)
        if target is self._active_tx:
            self._active_tx = None
        self.kernel.graph.invalidate()

    def create_checkpoint(self, snapshot: Optional[Snapshot] = None) -> Checkpoint:
        current = snapshot or self.capture()
        if hasattr(self.transactions, "checkpoint"):
            checkpoint = self.transactions.checkpoint(current)  # type: ignore[attr-defined]
        else:
            checkpoint = Checkpoint.create(
                current.version,
                payload_ref=current.data,
            )
        self.checkpoints[checkpoint.checkpoint_id] = checkpoint
        return checkpoint
