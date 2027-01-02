"""Conjuntos de valores, elementos y estados declarados con SymPy."""

from __future__ import annotations

from types import MappingProxyType
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, Iterable, Mapping, Optional

from sympy import And, Ge, Le, Lt, solve, ConditionSet, Eq, FiniteSet, Integer, Mod, Or, S, Symbol, srepr, sympify
from sympy.logic.boolalg import Boolean
from sympy.sets.sets import Set


class ValuesSet:
    """Conjunto = base de SymPy + reglas sobre un símbolo."""

    def __init__(self, symbol: Symbol, base: Set, rules: Iterable[Boolean] = ()):
        self.symbol = symbol
        self.base = base
        self.rules = tuple(rules)

        for rule in self.rules:
            extra = rule.free_symbols - {symbol}
            if extra:
                raise ValueError(f"La regla {rule} usa símbolos ajenos: {extra}")

    def where(self, *rules: Boolean) -> ValuesSet:
        return ValuesSet(self.symbol, self.base, self.rules + rules)

    def encode(self, value: Any):
        """Convierte un valor de Python a SymPy. No interpreta texto."""
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError(f"Se esperaba un número, no {value!r}")
        return sympify(value)

    def decode(self, v: Any) -> Any:
        """De SymPy a Python (resultado de una evolución)."""
        if v.is_Integer:
            return int(v)
        if v.is_real:
            return float(v)
        raise ValueError(f"No es un número real: {v}")

    def __contains__(self, value: Any) -> bool:
        try:
            v = self.encode(value)
        except ValueError:
            return False
        # Solo se acepta lo que SymPy puede demostrar como verdadero
        if self.base.contains(v) is not S.true:
            return False
        return all(r.subs(self.symbol, v) is S.true for r in self.rules)

    def as_sympy(self) -> Set:
        if not self.rules:
            return self.base
        return ConditionSet(self.symbol, And(*self.rules), self.base)


class CategorySet(ValuesSet):
    """Categorías con nombre. Dentro de SymPy cada una es un entero."""

    def __init__(self, symbol: Symbol, labels: Iterable[str]):
        self.labels = tuple(labels)
        super().__init__(symbol, FiniteSet(*range(len(self.labels))))

    def encode(self, value: Any):
        if value not in self.labels:
            raise ValueError(f"Categoría desconocida: {value!r}")
        return Integer(self.labels.index(value))

    def decode(self, v: Any) -> str:
        if v.is_Integer and 0 <= v < len(self.labels):
            return self.labels[int(v)]
        raise ValueError(f"Código de categoría inválido: {v}")

    def is_(self, label: str) -> Boolean:
        """Regla 'la variable vale esta categoría'."""
        return Eq(self.symbol, self.encode(label))


class StateElement:
    def __init__(self, possible_values: ValuesSet, value_source: Any = None):
        self.possible_values = possible_values
        self.symbol = possible_values.symbol
        self.variable = self.symbol.name
        self.value_source = value_source

    def validate_value(self, value: Any) -> None:
        if value not in self.possible_values:
            raise ValueError(f"Valor inválido para '{self.variable}': {value!r}")

    def get_value(self) -> Any:
        source = self.value_source
        value = source() if callable(source) else source
        self.validate_value(value)
        return value


class StateSpace:
    """El conjunto X: elementos más reglas que los relacionan."""

    def __init__(self, elements: Iterable[StateElement], invariants: Iterable[Boolean] = ()):
        self.elements = {e.variable: e for e in elements}
        self.invariants = tuple(invariants)

        known = {e.symbol for e in self.elements.values()}
        for rule in self.invariants:
            if rule.free_symbols - known:
                raise ValueError(f"La regla {rule} usa variables no declaradas")

    def state(self, **values: Any):
        if values.keys() != self.elements.keys():
            raise ValueError("Faltan o sobran variables")

        substitutions = {}
        for name, value in values.items():
            element = self.elements[name]
            element.validate_value(value)
            substitutions[element.symbol] = element.possible_values.encode(value)

        for rule in self.invariants:
            if rule.subs(substitutions, simultaneous=True) is not S.true:
                raise ValueError(f"No se cumple: {rule}")

        return MappingProxyType(values)



# =============================================
# DYNAMICS
# =============================================

def nxt(element: StateElement) -> Symbol:
    """Símbolo del valor siguiente de un elemento."""
    return Symbol(f"{element.variable}_next")


@dataclass(frozen=True)
class Predicate:
    """Condición con nombre sobre el estado actual y las entradas."""
    name: str
    expr: Boolean

    def holds(self, substitutions: Mapping) -> bool:
        result = self.expr.subs(substitutions, simultaneous=True)
        if result is S.true:
            return True
        if result is S.false:
            return False
        raise ValueError(f"No se puede decidir '{self.name}': {result}")


class Declaration(ABC):
    name: str
    when: Optional[Predicate]

    @abstractmethod
    def equations(self) -> tuple[Boolean, ...]: ...

    def symbols(self) -> set:
        found = set().union(*(e.free_symbols for e in self.equations()))
        if self.when:
            found |= self.when.expr.free_symbols
        return found


@dataclass(frozen=True)
class Function(Declaration):
    """Flujo explícito: elemento -> expresión de su valor siguiente."""
    name: str
    updates: Mapping[StateElement, Any]
    when: Optional[Predicate] = None

    def equations(self):
        # evaluate=False conserva la referencia aunque la expresión sea constante
        return tuple(Eq(nxt(el), sympify(x), evaluate=False)
                     for el, x in self.updates.items())


@dataclass(frozen=True)
class Equation(Declaration):
    """Relación implícita entre valores actuales y siguientes."""
    name: str
    relations: tuple[Boolean, ...]
    when: Optional[Predicate] = None

    def equations(self):
        return self.relations


def _blocks(equations, unknowns):
    """Agrupa las ecuaciones que comparten incógnitas."""
    blocks = []
    for eq in equations:
        inc, eqs, rest = eq.free_symbols & unknowns, [eq], []
        for other_inc, other_eqs in blocks:
            if inc & other_inc:
                inc |= other_inc
                eqs += other_eqs
            else:
                rest.append((other_inc, other_eqs))
        blocks = rest + [(inc, eqs)]
    return blocks


class CompiledDynamics:
    def __init__(self, space, declarations, inputs, rules_by_element):
        self.space = space
        self.declarations = declarations
        self.inputs = inputs
        self.rules_by_element = rules_by_element   # elemento -> declaraciones

    def step(self, state: Mapping[str, Any], inputs: Optional[Mapping[str, Any]] = None):
        inputs = dict(inputs or {})
        self.space.state(**state)                  # el punto de partida es válido
        if inputs.keys() != self.inputs.keys():
            raise ValueError("Faltan o sobran entradas")

        subs = {}
        for group, values in ((self.space.elements, state), (self.inputs, inputs)):
            for name, value in values.items():
                element = group[name]
                element.validate_value(value)
                subs[element.symbol] = element.possible_values.encode(value)

        active = [d for d in self.declarations
                  if d.when is None or d.when.holds(subs)]
        by_next = {nxt(e): e for e in self.space.elements.values()}

        equations = []
        for d in active:
            for eq in d.equations():
                reduced = eq.subs(subs, simultaneous=True)
                if reduced is S.false:
                    raise ValueError(f"Conflicto en la declaración '{d.name}'")
                if reduced is not S.true:
                    equations.append(reduced)

        new_state = dict(state)                    # lo no declarado se conserva
        for unknowns, eqs in _blocks(equations, set(by_next)):
            names = sorted(by_next[u].variable for u in unknowns)
            candidates = []
            for sol in solve(eqs, list(unknowns), dict=True):
                if any(u not in sol or sol[u].free_symbols for u in unknowns):
                    raise ValueError(f"{names} no queda determinado")
                try:
                    values = {by_next[u].variable:
                              by_next[u].possible_values.decode(sol[u])
                              for u in unknowns}
                except ValueError:
                    continue
                # el conjunto de cada elemento descarta soluciones
                if all(v in self.space.elements[n].possible_values
                       for n, v in values.items()):
                    candidates.append(values)
            if len(candidates) != 1:
                raise ValueError(
                    f"{names}: se esperaba 1 solución válida y hay {len(candidates)}")
            new_state.update(candidates[0])

        return self.space.state(**new_state)       # valida los invariantes


def compile_dynamics(space: StateSpace,
                     declarations: Iterable[Declaration],
                     inputs: Iterable[StateElement] = ()) -> CompiledDynamics:
    """Revisa las declaraciones y las relaciona con sus elementos."""
    declarations = tuple(declarations)
    inputs = {e.variable: e for e in inputs}
    if inputs.keys() & space.elements.keys():
        raise ValueError("Un nombre no puede ser estado y entrada a la vez")

    current = {e.symbol for e in [*space.elements.values(), *inputs.values()]}
    following = {nxt(e): e for e in space.elements.values()}
    index = {name: [] for name in space.elements}

    for d in declarations:
        unknown = d.symbols() - current - following.keys()
        if unknown:
            raise ValueError(f"'{d.name}' usa símbolos no declarados: {unknown}")
        if d.when and d.when.expr.free_symbols & following.keys():
            raise ValueError(f"'{d.name}': un predicado no puede usar valores futuros")

        if isinstance(d, Function):
            for element, expr in d.updates.items():
                if space.elements.get(element.variable) is not element:
                    raise ValueError(f"'{d.name}' modifica un elemento ajeno al estado")
                # conflicto detectable sin simular: constantes fuera del conjunto
                value = sympify(expr)
                if not value.free_symbols:
                    decoded = element.possible_values.decode(value)
                    element.validate_value(decoded)

        for eq in d.equations():
            touched = eq.free_symbols & following.keys()
            if not touched:
                raise ValueError(f"'{d.name}' no declara ningún cambio: {eq}")
        for s in d.symbols() & following.keys():
            index[following[s].variable].append(d)

    return CompiledDynamics(space, declarations, inputs,
                            {k: tuple(v) for k, v in index.items()})


if __name__ == "__main__":
    h = Symbol("nivel")
    nivel = StateElement(ValuesSet(h, S.Reals).where(Ge(h, 0), Le(h, 100)))
    valvula = StateElement(CategorySet(Symbol("valvula"), ["abierta", "cerrada"]))
    q = Symbol("caudal")
    caudal = StateElement(ValuesSet(q, S.Reals).where(Ge(q, 0)))
    abierta = valvula.possible_values.is_("abierta")

    X = StateSpace([nivel, valvula],
                   [Or(Lt(h, 100), valvula.possible_values.is_("cerrada"))])

    llena = Predicate("llena", And(abierta, Ge(h + q, 100)))
    sigue = Predicate("sigue", And(abierta, Lt(h + q, 100)))
    tanque = compile_dynamics(X, [
        Function("subir", {nivel: h + q}, when=sigue),
        Function("tope", {nivel: 100, valvula: 1}, when=llena),
    ], inputs=[caudal])

    x = {"nivel": 80, "valvula": "abierta"}
    for _ in range(3):
        x = tanque.step(x, {"caudal": 15})
        print(dict(x))

    # dos tanques: función + ecuación
    a_s, b_s = Symbol("a"), Symbol("b")
    a = StateElement(ValuesSet(a_s, S.Reals).where(Ge(a_s, 0)))
    b = StateElement(ValuesSet(b_s, S.Reals).where(Ge(b_s, 0)))
    par = compile_dynamics(StateSpace([a, b]), [
        Function("salida", {a: a_s - q}),
        Equation("conservacion", (Eq(nxt(a) + nxt(b), a_s + b_s),)),
    ], inputs=[caudal])
    print(dict(par.step({"a": 10, "b": 5}, {"caudal": 3})))

    # conflictos
    casos = [
        lambda: par.step({"a": 2, "b": 5}, {"caudal": 3}),
        lambda: compile_dynamics(StateSpace([a]), [Function("mala", {a: -1})]),
        lambda: compile_dynamics(StateSpace([a]), [
            Function("f1", {a: a_s + 1}), Function("f2", {a: a_s + 2})]).step({"a": 0}),
    ]
    for caso in casos:
        try:
            caso()
            print("SIN ERROR")
        except ValueError as error:
            print("Conflicto:", error)


if __name__ == "__main__":
    n = Symbol("n")
    pares = ValuesSet(n, S.Integers, [Eq(Mod(n, 2), 0)])
    assert 10 in pares and 3 not in pares and "a" not in pares

    h = Symbol("nivel")
    niveles = ValuesSet(h, S.Reals).where(Ge(h, 0), Le(h, 100))
    valvulas = CategorySet(Symbol("valvula"), ["abierta", "cerrada"])

    X = StateSpace(
        [StateElement(niveles, 40), StateElement(valvulas, "abierta")],
        [Or(Lt(h, 100), valvulas.is_("cerrada"))],
    )

    print(X.state(nivel=40, valvula="abierta"))
    print(X.state(nivel=100, valvula="cerrada"))
    try:
        X.state(nivel=100, valvula="abierta")
    except ValueError as error:
        print(error)

    print(niveles.as_sympy())
    print(srepr(X.invariants[0]))


















