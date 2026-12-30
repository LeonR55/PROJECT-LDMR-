# Syphen: construcción de un System

Todas las entidades viven en un `SystemicSpace` y se conectan por UUID. Al `System` se le suscriben con `suscribe_systemic_description(id)`.

Los bloques de código son consecutivos.

```python
from syphen import *
space = SystemicSpace()
system = System(space, label="Planta")
ID = lambda x: x.identificator.id
sub = lambda x: system.suscribe_systemic_description(ID(x))
```

## 1. `states`
**Clases:** `SystemState`, `VariableElement`, `DiscreteStateElement`, `DependentExpressionElement`, `FunctionElement`, `ValueConstraints`.
**Flujo:** estado → elementos → `add_element` → `compile_state` → suscribir.

```python
state = SystemState(space)
temp = VariableElement(space, "temp", 20.0, ValueConstraints(minimum=-50, maximum=150))
modo = DiscreteStateElement(space, "modo", "off", ["off", "on"])
kelvin = DependentExpressionElement(space, "kelvin", temp.symbol + 273.15)
for e in (temp, modo, kelvin):
    state.add_element(ID(e))
state.compile_state({kelvin.symbol: kelvin.expression})
sub(state)
```

**Limitaciones:** solo escalares reales y categorías; no se quitan elementos; hay que recompilar tras agregarlos; `update_state_values` no registra historial.

## 2. `structures`
**Clases:** `SystemStructure`, `StateCouplingStructure`, `FlowBusStructure`, `Component`, `SystemRelation` y derivadas.
**Flujo:** componentes → estado y processor de cada uno → estructura → nodos → relaciones → suscribir.

```python
def tanque(nombre, litros):
    c = Component(space, label=nombre)
    n = VariableElement(space, "nivel", litros, ValueConstraints(minimum=0))
    c.system_state.add_element(ID(n))
    c.processor.bind_state(c.system_state)
    return c, n

a, na = tanque("A", 80.0)
b, nb = tanque("B", 10.0)

bus = FlowBusStructure(space)
for x in (a, b):
    bus.add_component(ID(x))
    bus.add_node(ID(x.processor))
flujo = ContinuousFlowRelation(space, ID(a.processor), ID(na), ID(b.processor), ID(nb), rate=2.0)
bus.add_relation(ID(flujo))
sub(bus)

acople = StateCouplingStructure(space)
for x in (a, b):
    acople.add_component(ID(x))
espejo = StateCouplingRelation(space, ID(a), ID(na), ID(b), ID(nb), transform=lambda v: v / 2)
acople.add_relation(ID(espejo))
sub(acople)   # solo actúa al llamar propagate() o desde un Process
```

**Limitaciones:** un componente no se suscribe directamente; los flujos continuos solo unen processors e ignoran los puertos; la propagación cíclica admite un escritor por destino; la topología no cambia mediante acciones de `Process`.

## 3. `processors`
**Clases:** `SystemProcessor`, `Port`, `Token`, `FlowCohort`, `TokenProcessingResult`.
**Flujo:** processors → puerto (con destino) → `add_port` → suscribir → generar token → emitir → entregar.

```python
origen, destino = SystemProcessor(space), SystemProcessor(space)
puerto = Port(space, ID(destino))
origen.add_port(ID(puerto))
sub(origen); sub(destino)

lote = origen.generate_cohort(5, {"prioridad": "alta"})
origen.emit_token(ID(lote), ID(puerto))   # queda en la cola
puerto.clear_out_port()                   # entrega manual
assert ID(lote) in destino.token_deposit
```

**Limitaciones:** sin capacidades, tiempos de tránsito ni disciplina de colas; `process_token` solo escribe variables numéricas.

## 4. `processes`
**Clases:** `Process`, `ProcessTrigger`, `ProcessAction`, `ProcessCondition`, `ProcessExpression`, `ProcessValueRef` (las administra `ProcessManager`).
**Flujo:** referencias → expresiones → condición → trigger y acción → `Process` → suscribir → ejecutar.

```python
ref = ProcessValueRef(space, ProcessValueScope.SYSTEM_STATE, ID(temp), ID(state))
leer = ProcessExpression(space, ProcessExpressionOperator.READ, value_ref_id=ID(ref))
lim = ProcessExpression(space, ProcessExpressionOperator.CONSTANT, value=15.0)
cond = ProcessCondition(space, ProcessConditionOperator.GREATER, (ID(leer), ID(lim)))
trig = ProcessTrigger(space, ProcessTriggerKind.CONDITION, condition_id=ID(cond))
acc = ProcessAction(space, ProcessActionKind.ADVANCE_FLOW_BUS, structure_id=ID(bus), duration=1.0)

p = Process(space, ID(system), label="bombeo")
p.add_trigger(ID(trig)); p.add_action(ID(acc))
sub(p)
system.processes.enable_history()
assert system.processes.run_condition_processes() == 1
assert b.system_state.read_value(ID(nb)) == 12.0
```

**Limitaciones:** expresiones binarias y escalares; las condiciones disparan por flanco; la ejecución no es totalmente atómica. **Fallo conocido:** `READ` de una expresión derivada falla si es la única compilada.

## Desacoplamientos y acoplamientos propuestos

| Prioridad | Hoy | Debería |
|---|---|---|
| Alta | `ODEIntegrator` no comparte reloj ni eventos con SimPy | un solo planificador que integre hasta cada evento |
| Alta | Los estados de componentes no son visibles para `READ` salvo que se suscriban | resolver estados a través de las estructuras |
| Alta | `Component.processes` no se ejecuta | que `ProcessManager` los incluya, con un orden definido |
| Media | `Component.processor` nace sin estado | vincularlo a `system_state` por defecto |
| Media | La emisión y la entrega de tokens son separadas | entrega programada por el runtime |
| Media | `component_structure` y `Component.system` no se integran con el sistema padre | definir una jerarquía de subsistemas |
| Baja | Las propiedades semánticas no intervienen en procesos | permitir leerlas mediante `ProcessValueRef` |

La prioridad es una propuesta y depende de los sistemas que se quieran modelar.
