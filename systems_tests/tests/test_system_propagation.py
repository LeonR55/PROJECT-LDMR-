import unittest
from math import cos, sin

from core_engine.syphen import (
    CategoricalStateCouplingRelation,
    Component,
    ContinuousFlowRelation,
    DiscreteStateElement,
    FlowBusStructure,
    ODEIntegrator,
    Port,
    Process,
    ProcessAction,
    ProcessActionKind,
    ProcessCondition,
    ProcessConditionOperator,
    ProcessExpression,
    ProcessExpressionOperator,
    ProcessTrigger,
    ProcessTriggerKind,
    ProcessValueRef,
    ProcessValueScope,
    StateCouplingRelation,
    StateCouplingStructure,
    System,
    SystemProcessor,
    SystemState,
    SystemicSpace,
    ValueConstraints,
    VariableElement,
)


class SystemPropagationTests(unittest.TestCase):
    
    def test_numeric_cycle_propagates_to_fixed_point(self):
        space = SystemicSpace()
        left = Component(space)
        right = Component(space)
        left_value = VariableElement(space, "left_value", 0.0)
        right_value = VariableElement(space, "right_value", 0.0)
        left.system_state.add_element(left_value.identificator.id)
        right.system_state.add_element(right_value.identificator.id)
        structure = StateCouplingStructure(space)
        structure.add_component(left.identificator.id)
        structure.add_component(right.identificator.id)
        left_to_right = StateCouplingRelation(
            space,
            left.identificator.id,
            left_value.identificator.id,
            right.identificator.id,
            right_value.identificator.id,
            lambda value: 0.5 * value + 1,
        )
        right_to_left = StateCouplingRelation(
            space,
            right.identificator.id,
            right_value.identificator.id,
            left.identificator.id,
            left_value.identificator.id,
            lambda value: 0.5 * value + 1,
        )
        structure.add_relation(left_to_right.identificator.id)
        structure.add_relation(right_to_left.identificator.id)

        structure.propagate()

        self.assertAlmostEqual(left.system_state.read_value(left_value.identificator.id), 2.0)
        self.assertAlmostEqual(right.system_state.read_value(right_value.identificator.id), 2.0)

    def test_categorical_cycle_propagates_and_nonconvergence_is_atomic(self):
        space = SystemicSpace()
        first = Component(space)
        second = Component(space)
        first_phase = DiscreteStateElement(
            space,
            "first_phase",
            "idle",
            ("idle", "ready"),
        )
        second_phase = DiscreteStateElement(
            space,
            "second_phase",
            "idle",
            ("idle", "ready"),
        )
        first.system_state.add_element(first_phase.identificator.id)
        second.system_state.add_element(second_phase.identificator.id)
        structure = StateCouplingStructure(space)
        structure.add_component(first.identificator.id)
        structure.add_component(second.identificator.id)
        first_to_second = CategoricalStateCouplingRelation(
            space,
            first.identificator.id,
            first_phase.identificator.id,
            second.identificator.id,
            second_phase.identificator.id,
            lambda _value: "ready",
        )
        second_to_first = CategoricalStateCouplingRelation(
            space,
            second.identificator.id,
            second_phase.identificator.id,
            first.identificator.id,
            first_phase.identificator.id,
            lambda _value: "ready",
        )
        structure.add_relation(first_to_second.identificator.id)
        structure.add_relation(second_to_first.identificator.id)

        structure.propagate()

        self.assertEqual(
            first.system_state.read_discrete_value(first_phase.identificator.id),
            "ready",
        )
        self.assertEqual(
            second.system_state.read_discrete_value(second_phase.identificator.id),
            "ready",
        )

        first_to_second.transform = lambda value: (
            "ready" if value == "idle" else "idle"
        )
        second_to_first.transform = lambda value: (
            "ready" if value == "idle" else "idle"
        )
        first.system_state.set_discrete_value(first_phase.identificator.id, "idle")
        second.system_state.set_discrete_value(second_phase.identificator.id, "idle")
        with self.assertRaises(RuntimeError):
            structure.propagate(max_iterations=4)
        self.assertEqual(
            first.system_state.read_discrete_value(first_phase.identificator.id),
            "idle",
        )
        self.assertEqual(
            second.system_state.read_discrete_value(second_phase.identificator.id),
            "idle",
        )

    def test_categorical_state_condition_triggers_categorical_update(self):
        space = SystemicSpace()
        state = SystemState(space)
        mode = DiscreteStateElement(
            space,
            "mode",
            "waiting",
            ("waiting", "active"),
        )
        result = DiscreteStateElement(
            space,
            "result",
            "pending",
            ("pending", "accepted"),
        )
        state.add_element(mode.identificator.id)
        state.add_element(result.identificator.id)
        system = System(space)
        system.suscribe_systemic_description(state.identificator.id)
        mode_ref = ProcessValueRef(
            space,
            ProcessValueScope.SYSTEM_STATE,
            mode.identificator.id,
            state.identificator.id,
        )
        mode_read = ProcessExpression(
            space,
            ProcessExpressionOperator.READ,
            value_ref_id=mode_ref.identificator.id,
        )
        waiting = ProcessExpression(
            space,
            ProcessExpressionOperator.DISCRETE_CONSTANT,
            value="waiting",
        )
        condition = ProcessCondition(
            space,
            ProcessConditionOperator.EQUAL,
            (mode_read.identificator.id, waiting.identificator.id),
        )
        trigger = ProcessTrigger(
            space,
            ProcessTriggerKind.CONDITION,
            condition_id=condition.identificator.id,
        )
        accepted = ProcessExpression(
            space,
            ProcessExpressionOperator.DISCRETE_CONSTANT,
            value="accepted",
        )
        action = ProcessAction(
            space,
            ProcessActionKind.SET_STATE_VALUE,
            expression_id=accepted.identificator.id,
            state_id=state.identificator.id,
            element_id=result.identificator.id,
        )
        process = Process(space, system.identificator.id)
        process.add_trigger(trigger.identificator.id)
        process.add_action(action.identificator.id)
        system.suscribe_systemic_description(process.identificator.id)

        system.processes.run_simpy(until=1.1, condition_interval=0.5)

        self.assertEqual(
            state.read_discrete_value(result.identificator.id),
            "accepted",
        )

    def test_ode_integrates_feedback_across_component_states(self):
        space = SystemicSpace()
        system = System(space)
        left_component = Component(space)
        right_component = Component(space)
        x = VariableElement(space, "x", 1.0)
        y = VariableElement(space, "y", 2.0)
        left_component.system_state.add_element(x.identificator.id)
        right_component.system_state.add_element(y.identificator.id)
        system.suscribe_systemic_description(left_component.system_state.identificator.id)
        system.suscribe_systemic_description(right_component.system_state.identificator.id)
        system.processes.enable_history()
        integrator = ODEIntegrator(
            (left_component.system_state, right_component.system_state),
            (x.identificator.id, y.identificator.id),
            lambda _time, values: (values[1], -values[0]),
        )

        trajectory = integrator.integrate((0.0, 0.2), t_eval=(0.0, 0.2))

        self.assertAlmostEqual(
            left_component.system_state.read_value(x.identificator.id),
            cos(0.2) + 2 * sin(0.2),
            places=3,
        )
        self.assertAlmostEqual(
            right_component.system_state.read_value(y.identificator.id),
            2 * cos(0.2) - sin(0.2),
            places=3,
        )
        self.assertEqual(len(trajectory.values[x.identificator.id]), 2)

    def test_coupled_ode_constraint_failure_does_not_partially_commit(self):
        space = SystemicSpace()
        left = Component(space)
        right = Component(space)
        x = VariableElement(space, "bounded_x", 0.0, ValueConstraints(0, 1))
        y = VariableElement(space, "bounded_y", 0.0, ValueConstraints(0, 0.5))
        left.system_state.add_element(x.identificator.id)
        right.system_state.add_element(y.identificator.id)
        integrator = ODEIntegrator(
            (left.system_state, right.system_state),
            (x.identificator.id, y.identificator.id),
            lambda _time, _values: (1.0, 1.0),
        )

        with self.assertRaises(ValueError):
            integrator.integrate((0.0, 1.0))

        self.assertEqual(left.system_state.read_value(x.identificator.id), 0.0)
        self.assertEqual(right.system_state.read_value(y.identificator.id), 0.0)


class ProcessorFlowTests(unittest.TestCase):
    def make_processor(self, space, inventory_name, initial_inventory):
        processor = SystemProcessor(space)
        state = SystemState(space)
        inventory = VariableElement(
            space,
            inventory_name,
            initial_inventory,
            ValueConstraints(0),
        )
        state.add_element(inventory.identificator.id)
        processor.bind_state(state)
        return processor, state, inventory

    def test_continuous_flow_transfers_and_conserves_inventory(self):
        space = SystemicSpace()
        source, source_state, source_stock = self.make_processor(
            space,
            "source_stock",
            10.0,
        )
        target, target_state, target_stock = self.make_processor(
            space,
            "target_stock",
            1.0,
        )
        structure = FlowBusStructure(space)
        structure.add_node(source.identificator.id)
        structure.add_node(target.identificator.id)
        flow = ContinuousFlowRelation(
            space,
            source.identificator.id,
            source_stock.identificator.id,
            target.identificator.id,
            target_stock.identificator.id,
            rate=2.0,
        )
        structure.add_relation(flow.identificator.id)

        transferred = structure.advance(duration=1.5, now=3.0)

        self.assertAlmostEqual(transferred[flow.identificator.id], 3.0)
        self.assertAlmostEqual(source_state.read_value(source_stock.identificator.id), 7.0)
        self.assertAlmostEqual(target_state.read_value(target_stock.identificator.id), 4.0)
        self.assertAlmostEqual(
            source_state.read_value(source_stock.identificator.id)
            + target_state.read_value(target_stock.identificator.id),
            11.0,
        )

    def test_continuous_flow_uses_a_declared_processor_port(self):
        space = SystemicSpace()
        source, source_state, source_stock = self.make_processor(
            space,
            "ported_source",
            3.0,
        )
        target, target_state, target_stock = self.make_processor(
            space,
            "ported_target",
            0.0,
        )
        port = Port(space, target.identificator.id)
        source.add_port(port.identificator.id)
        structure = FlowBusStructure(space)
        structure.add_node(source.identificator.id)
        structure.add_node(target.identificator.id)
        flow = ContinuousFlowRelation(
            space,
            source.identificator.id,
            source_stock.identificator.id,
            target.identificator.id,
            target_stock.identificator.id,
            rate=2.0,
            port_id=port.identificator.id,
        )
        structure.add_relation(flow.identificator.id)

        transferred = structure.advance(duration=0.5)

        self.assertAlmostEqual(transferred[flow.identificator.id], 1.0)
        self.assertAlmostEqual(source_state.read_value(source_stock.identificator.id), 2.0)
        self.assertAlmostEqual(target_state.read_value(target_stock.identificator.id), 1.0)

    def test_continuous_flow_rejects_overdraw_without_partial_commit(self):
        space = SystemicSpace()
        source, source_state, source_stock = self.make_processor(
            space,
            "limited_stock",
            1.0,
        )
        target, target_state, target_stock = self.make_processor(
            space,
            "empty_stock",
            0.0,
        )
        structure = FlowBusStructure(space)
        structure.add_node(source.identificator.id)
        structure.add_node(target.identificator.id)
        flow = ContinuousFlowRelation(
            space,
            source.identificator.id,
            source_stock.identificator.id,
            target.identificator.id,
            target_stock.identificator.id,
            rate=2.0,
        )
        structure.add_relation(flow.identificator.id)

        with self.assertRaises(ValueError):
            structure.advance(duration=1.0)

        self.assertEqual(source_state.read_value(source_stock.identificator.id), 1.0)
        self.assertEqual(target_state.read_value(target_stock.identificator.id), 0.0)

    def test_process_execute_rolls_back_state_when_flow_fails(self):
        space = SystemicSpace()
        system = System(space)
        state = SystemState(space)
        marker = VariableElement(space, "marker", 0.0)
        state.add_element(marker.identificator.id)
        system.suscribe_systemic_description(state.identificator.id)

        source, source_state, source_stock = self.make_processor(
            space,
            "atomic_source",
            1.0,
        )
        target, target_state, target_stock = self.make_processor(
            space,
            "atomic_target",
            0.0,
        )
        system.suscribe_systemic_description(source.identificator.id)
        system.suscribe_systemic_description(target.identificator.id)
        structure = FlowBusStructure(space)
        system.suscribe_systemic_description(structure.identificator.id)
        structure.add_node(source.identificator.id)
        structure.add_node(target.identificator.id)
        flow = ContinuousFlowRelation(
            space,
            source.identificator.id,
            source_stock.identificator.id,
            target.identificator.id,
            target_stock.identificator.id,
            rate=2.0,
        )
        structure.add_relation(flow.identificator.id)

        trigger = ProcessTrigger(
            space,
            ProcessTriggerKind.INTERVAL,
            interval=1.0,
        )
        set_action = ProcessAction(
            space,
            ProcessActionKind.SET_STATE_VALUE,
            expression_id=ProcessExpression(
                space,
                ProcessExpressionOperator.CONSTANT,
                value=9.0,
            ).identificator.id,
            state_id=state.identificator.id,
            element_id=marker.identificator.id,
        )
        flow_action = ProcessAction(
            space,
            ProcessActionKind.ADVANCE_FLOW_BUS,
            structure_id=structure.identificator.id,
            duration=1.0,
        )
        process = Process(space, system.identificator.id)
        process.add_trigger(trigger.identificator.id)
        process.add_action(set_action.identificator.id)
        process.add_action(flow_action.identificator.id)
        system.suscribe_systemic_description(process.identificator.id)

        with self.assertRaises(ValueError):
            system.processes.run_process(
                process.identificator.id,
                trigger.identificator.id,
                now=0.0,
            )

        self.assertEqual(state.read_value(marker.identificator.id), 0.0)
        self.assertEqual(source_state.read_value(source_stock.identificator.id), 1.0)
        self.assertEqual(target_state.read_value(target_stock.identificator.id), 0.0)

    def test_process_action_advances_continuous_flow(self):
        space = SystemicSpace()
        system = System(space)
        source, source_state, source_stock = self.make_processor(
            space,
            "scheduled_source",
            4.0,
        )
        target, target_state, target_stock = self.make_processor(
            space,
            "scheduled_target",
            0.0,
        )
        system.suscribe_systemic_description(source.identificator.id)
        system.suscribe_systemic_description(target.identificator.id)
        structure = FlowBusStructure(space)
        system.suscribe_systemic_description(structure.identificator.id)
        structure.add_node(source.identificator.id)
        structure.add_node(target.identificator.id)
        flow = ContinuousFlowRelation(
            space,
            source.identificator.id,
            source_stock.identificator.id,
            target.identificator.id,
            target_stock.identificator.id,
            rate=1.5,
        )
        structure.add_relation(flow.identificator.id)
        trigger = ProcessTrigger(
            space,
            ProcessTriggerKind.INTERVAL,
            interval=0.5,
            initial_delay=0,
        )
        action = ProcessAction(
            space,
            ProcessActionKind.ADVANCE_FLOW_BUS,
            structure_id=structure.identificator.id,
            duration=0.5,
        )
        process = Process(space, system.identificator.id)
        process.add_trigger(trigger.identificator.id)
        process.add_action(action.identificator.id)
        system.suscribe_systemic_description(process.identificator.id)

        system.processes.run_simpy(until=1.1)

        self.assertAlmostEqual(source_state.read_value(source_stock.identificator.id), 1.75)
        self.assertAlmostEqual(target_state.read_value(target_stock.identificator.id), 2.25)

    def test_cohorts_merge_and_route_through_existing_token_ports(self):
        space = SystemicSpace()
        source = SystemProcessor(space)
        target = SystemProcessor(space)
        first = source.generate_cohort(
            12,
            {"floor": 1, "needs_help": False},
            label="visitors-a",
        )
        second = source.generate_cohort(
            8,
            {"floor": 1, "needs_help": False},
            label="visitors-b",
        )

        cohort = source.merge_cohorts(
            (first.identificator.id, second.identificator.id)
        )

        self.assertEqual(cohort.population, 20)
        self.assertEqual(len(source.token_deposit), 1)
        departing = source.split_cohort(
            cohort.identificator.id,
            5,
            label="visitors-departing",
        )
        self.assertEqual(cohort.population, 15)
        self.assertEqual(departing.population, 5)
        port = Port(space, target.identificator.id)
        source.add_port(port.identificator.id)
        source.emit_token(departing.identificator.id, port.identificator.id)
        port.clear_out_port()

        self.assertIs(target.token_deposit[departing.identificator.id], departing)
        assert isinstance(departing.charge, SystemState)
        self.assertEqual(
            departing.charge.read_discrete_value(
                departing.attribute_elements["needs_help"]
            ),
            False,
        )


if __name__ == "__main__":
    unittest.main()
