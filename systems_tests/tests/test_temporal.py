import unittest
from datetime import datetime, timedelta, timezone
from uuid import uuid4
from unittest.mock import patch

import numpy as np
import sympy as sym

from core_engine.syphen import (
    ChangeSet,
    Ref,
    Sequence,
    StateScopeAdapter,
    DiscreteStateElement,
    DependentExpressionElement,
    Component,
    ODEIntegrator,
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
    System,
    SystemState,
    SystemStructure,
    SystemicSpace,
    ValueConstraints,
    VariableElement,
)


class TemporalFeaturesTests(unittest.TestCase):
    def test_temporal_api_is_owned_by_system_processes(self):
        system = System(SystemicSpace())

        self.assertFalse(hasattr(system, "simulation_time"))
        self.assertFalse(hasattr(system, "run_simpy"))
        self.assertFalse(hasattr(system, "enable_history"))
        self.assertTrue(hasattr(system.processes, "simulation_time"))
        self.assertTrue(hasattr(system.processes, "run_simpy"))
        self.assertTrue(hasattr(system.processes, "enable_history"))

    def test_phase_two_ref_and_changeset_are_available(self):
        ref = Ref(ProcessValueScope.SIMULATION_TIME)
        first = ChangeSet(read_version=4)
        second = ChangeSet(read_version=4)

        merged = first.merge(second)

        self.assertEqual(ref.scope, ProcessValueScope.SIMULATION_TIME)
        self.assertEqual(merged.read_version, 4)

    def test_process_add_action_translates_to_phase_ordered_body(self):
        space = SystemicSpace()
        system = System(space)
        state = SystemState(space)
        value = VariableElement(space, "value", 1.0)
        state.add_element(value.identificator.id)
        system.suscribe_systemic_description(state.identificator.id)

        trigger = ProcessTrigger(
            space,
            ProcessTriggerKind.MANUAL,
        )
        expression = ProcessExpression(
            space,
            ProcessExpressionOperator.CONSTANT,
            value=7.0,
        )
        action = ProcessAction(
            space,
            ProcessActionKind.SET_STATE_VALUE,
            expression_id=expression.identificator.id,
            state_id=state.identificator.id,
            element_id=value.identificator.id,
        )
        process = Process(space, system.identificator.id)
        process.add_trigger(trigger.identificator.id)
        process.add_action(action.identificator.id)

        self.assertIsInstance(process.body, Sequence)
        self.assertEqual(len(process._set_assignments), 1)
        process.add_action(action.identificator.id)
        self.assertEqual(len(process.action_ids), 1)
        self.assertEqual(len(process._set_assignments), 1)

    def test_grouped_assignments_commit_once_and_record_history(self):
        space = SystemicSpace()
        system = System(space)
        state = SystemState(space)
        a = VariableElement(space, "a", 8.0)
        b = VariableElement(space, "b", 0.0)
        state.add_element(a.identificator.id)
        state.add_element(b.identificator.id)
        system.suscribe_systemic_description(state.identificator.id)
        history = system.processes.enable_history()
        trigger = ProcessTrigger(space, ProcessTriggerKind.MANUAL)
        a_expression = ProcessExpression(
            space,
            ProcessExpressionOperator.CONSTANT,
            value=3.0,
        )
        b_expression = ProcessExpression(
            space,
            ProcessExpressionOperator.CONSTANT,
            value=7.0,
        )
        a_action = ProcessAction(
            space,
            ProcessActionKind.SET_STATE_VALUE,
            expression_id=a_expression.identificator.id,
            state_id=state.identificator.id,
            element_id=a.identificator.id,
        )
        b_action = ProcessAction(
            space,
            ProcessActionKind.SET_STATE_VALUE,
            expression_id=b_expression.identificator.id,
            state_id=state.identificator.id,
            element_id=b.identificator.id,
        )
        process = Process(space, system.identificator.id)
        process.add_trigger(trigger.identificator.id)
        process.add_action(a_action.identificator.id)
        process.add_action(b_action.identificator.id)
        system.suscribe_systemic_description(process.identificator.id)

        self.assertTrue(
            process.execute(
                trigger.identificator.id,
                now=0.0,
            )
        )
        self.assertEqual(state.read_value(a.identificator.id), 3.0)
        self.assertEqual(state.read_value(b.identificator.id), 7.0)
        self.assertGreaterEqual(len(history.samples), 2)

    def test_unadapted_process_value_scope_fails_explicitly(self):
        space = SystemicSpace()
        with self.assertRaises(NotImplementedError):
            ProcessValueRef(
                space,
                ProcessValueScope.SEMANTIC_STATE,
            )

    def make_state(self, **variables):
        space = SystemicSpace()
        state = SystemState(space)
        elements = {
            name: VariableElement(space, name, value, constraints)
            for name, (value, constraints) in variables.items()
        }
        for element in elements.values():
            state.add_element(element.identificator.id)
        system = System(space)
        system.suscribe_systemic_description(state.identificator.id)
        return space, system, state, elements

    def test_single_derived_expression_returns_mapping_result(self):
        space = SystemicSpace()
        state = SystemState(space)
        x = VariableElement(space, "x", 3.0)
        state.add_element(x.identificator.id)
        derived = DependentExpressionElement(
            space,
            "square",
            sym.Pow(x.symbol, 2),
        )
        state.add_element(derived.identificator.id)

        state.compile_state({derived.symbol: derived.expression})
        result = state.evaluate()

        self.assertIn(derived.symbol, result)
        self.assertEqual(float(result[derived.symbol]), 9.0)
        vector_result = state.evaluate(
            custom_values={"x": np.array([1.0, 2.0, 3.0])}
        )
        np.testing.assert_array_equal(
            vector_result[derived.symbol],
            np.array([1.0, 4.0, 9.0]),
        )

    def test_component_state_is_resolved_for_process_read(self):
        space = SystemicSpace()
        system = System(space)
        component = Component(space, label="Tank")
        level = VariableElement(space, "level", 3.0)
        component.system_state.add_element(level.identificator.id)
        structure = SystemStructure(space)
        structure.add_component(component.identificator.id)
        system.suscribe_systemic_description(structure.identificator.id)
        reference = ProcessValueRef(
            space,
            ProcessValueScope.SYSTEM_STATE,
            level.identificator.id,
            component.system_state.identificator.id,
        )
        expression = ProcessExpression(
            space,
            ProcessExpressionOperator.READ,
            value_ref_id=reference.identificator.id,
        )

        self.assertEqual(expression.evaluate(system, None), 3.0)

    def test_history_records_numeric_samples_and_discrete_events(self):
        _, system, state, elements = self.make_state(level=(1.0, None))
        history = system.processes.enable_history()

        state.set_value(elements["level"].identificator.id, 2.0)
        system.processes.record_discrete(
            state.identificator.id,
            elements["level"].identificator.id,
            "high",
        )

        self.assertEqual(len(history.samples), 2)
        self.assertEqual(history.samples[-1].values[elements["level"].identificator.id], 2.0)
        self.assertEqual(history.discrete_events[-1].value, "high")

    def test_history_exposes_numeric_element_trajectory(self):
        _, system, state, elements = self.make_state(position=(0.0, None))
        history = system.processes.enable_history()
        position_id = elements["position"].identificator.id

        state.set_value(position_id, 0.043)
        state.set_value(position_id, 0.086)

        trajectory = history.trajectory(state.identificator.id, position_id)

        np.testing.assert_array_equal(trajectory.times, (0.0, 0.0, 0.0))
        np.testing.assert_array_equal(
            trajectory.values[position_id],
            (0.0, 0.043, 0.086),
        )
        with self.assertRaises(KeyError):
            history.trajectory(uuid4(), position_id)

    def test_discrete_state_changes_are_part_of_the_trajectory(self):
        space = SystemicSpace()
        state = SystemState(space)
        phase = DiscreteStateElement(
            space,
            "phase",
            initial_value="idle",
            allowed_values=("idle", "active"),
        )
        state.add_element(phase.identificator.id)
        system = System(space)
        system.suscribe_systemic_description(state.identificator.id)
        history = system.processes.enable_history()

        state.set_discrete_value(phase.identificator.id, "active")

        self.assertEqual(history.samples[0].values[phase.identificator.id], "idle")
        self.assertEqual(history.samples[-1].values[phase.identificator.id], "active")
        self.assertEqual(
            history.discrete_events[-1].element_id,
            phase.identificator.id,
        )
        with self.assertRaises(ValueError):
            state.set_discrete_value(phase.identificator.id, "unknown")
        with self.assertRaises(TypeError):
            history.trajectory(state.identificator.id, phase.identificator.id)
        discrete_ref = ProcessValueRef(
            space,
            ProcessValueScope.SYSTEM_STATE,
            phase.identificator.id,
            state.identificator.id,
        )
        discrete_read = ProcessExpression(
            space,
            ProcessExpressionOperator.READ,
            value_ref_id=discrete_ref.identificator.id,
        )
        self.assertEqual(discrete_read.evaluate(system, None), "active")

    def test_condition_trigger_fires_once_per_rising_edge(self):
        space, system, state, elements = self.make_state(
            active=(1.0, None),
            count=(0.0, None),
        )
        active = elements["active"]
        count = elements["count"]
        active_ref = ProcessValueRef(
            space,
            ProcessValueScope.SYSTEM_STATE,
            active.identificator.id,
            state.identificator.id,
        )
        active_value = ProcessExpression(
            space,
            ProcessExpressionOperator.READ,
            value_ref_id=active_ref.identificator.id,
        )
        zero = ProcessExpression(
            space,
            ProcessExpressionOperator.CONSTANT,
            value=0.0,
        )
        condition = ProcessCondition(
            space,
            ProcessConditionOperator.GREATER,
            (active_value.identificator.id, zero.identificator.id),
        )
        trigger = ProcessTrigger(
            space,
            ProcessTriggerKind.CONDITION,
            condition_id=condition.identificator.id,
        )
        one = ProcessExpression(
            space,
            ProcessExpressionOperator.CONSTANT,
            value=1.0,
        )
        action = ProcessAction(
            space,
            ProcessActionKind.SET_STATE_VALUE,
            expression_id=one.identificator.id,
            state_id=state.identificator.id,
            element_id=count.identificator.id,
        )
        process = Process(space, system.identificator.id)
        process.add_trigger(trigger.identificator.id)
        process.add_action(action.identificator.id)
        system.suscribe_systemic_description(process.identificator.id)

        system.processes.run_simpy(until=2.1, condition_interval=0.5)

        self.assertEqual(state.read_value(count.identificator.id), 1.0)

    def test_condition_is_evaluated_once_per_trigger_dispatch(self):
        space, system, state, elements = self.make_state(
            active=(1.0, None),
            count=(0.0, None),
        )
        active_value = ProcessExpression(
            space,
            ProcessExpressionOperator.READ,
            value_ref_id=ProcessValueRef(
                space,
                ProcessValueScope.SYSTEM_STATE,
                elements["active"].identificator.id,
                state.identificator.id,
            ).identificator.id,
        )
        zero = ProcessExpression(
            space,
            ProcessExpressionOperator.CONSTANT,
            value=0.0,
        )
        condition = ProcessCondition(
            space,
            ProcessConditionOperator.GREATER,
            (active_value.identificator.id, zero.identificator.id),
        )
        trigger = ProcessTrigger(
            space,
            ProcessTriggerKind.CONDITION,
            condition_id=condition.identificator.id,
        )
        action = ProcessAction(
            space,
            ProcessActionKind.SET_STATE_VALUE,
            expression_id=ProcessExpression(
                space,
                ProcessExpressionOperator.CONSTANT,
                value=1.0,
            ).identificator.id,
            state_id=state.identificator.id,
            element_id=elements["count"].identificator.id,
        )
        process = Process(space, system.identificator.id)
        process.add_trigger(trigger.identificator.id)
        process.add_action(action.identificator.id)
        system.suscribe_systemic_description(process.identificator.id)

        with patch.object(
            condition,
            "evaluate",
            wraps=condition.evaluate,
        ) as evaluate:
            system.processes.trigger_processes(
                ProcessTriggerKind.CONDITION,
                now=0.0,
            )

        evaluate.assert_called_once()
        self.assertEqual(state.read_value(elements["count"].identificator.id), 1.0)

    def test_calendar_trigger_uses_aware_datetime_origin(self):
        space, system, state, elements = self.make_state(value=(0.0, None))
        value = elements["value"]
        origin = datetime(2026, 1, 1, tzinfo=timezone.utc)
        trigger = ProcessTrigger(
            space,
            ProcessTriggerKind.CALENDAR,
            scheduled_at=origin + timedelta(seconds=2),
        )
        expression = ProcessExpression(
            space,
            ProcessExpressionOperator.CONSTANT,
            value=5.0,
        )
        action = ProcessAction(
            space,
            ProcessActionKind.SET_STATE_VALUE,
            expression_id=expression.identificator.id,
            state_id=state.identificator.id,
            element_id=value.identificator.id,
        )
        process = Process(space, system.identificator.id)
        process.add_trigger(trigger.identificator.id)
        process.add_action(action.identificator.id)
        system.suscribe_systemic_description(process.identificator.id)

        system.processes.run_simpy(until=1.5, calendar_origin=origin)
        self.assertEqual(state.read_value(value.identificator.id), 0.0)
        system.processes.run_simpy(until=2.1)

        self.assertEqual(state.read_value(value.identificator.id), 5.0)
        self.assertEqual(
            system.processes.simulation_datetime,
            origin + timedelta(seconds=2.1),
        )

    def test_ode_integrator_commits_final_value_and_records_path(self):
        _, system, state, elements = self.make_state(level=(1.0, None))
        history = system.processes.enable_history()
        element_id = elements["level"].identificator.id
        integrator = ODEIntegrator(
            state,
            (element_id,),
            lambda _time, values: values,
        )

        trajectory = integrator.integrate(
            (0.0, 1.0),
            t_eval=(0.0, 0.5, 1.0),
        )

        self.assertEqual(len(trajectory.times), 3)
        self.assertAlmostEqual(state.read_value(element_id), np.e, places=3)
        self.assertEqual(len(history.samples), 4)
        final_value = history.samples[-1].values[element_id]
        assert isinstance(final_value, float)
        self.assertAlmostEqual(
            final_value,
            np.e,
            places=3,
        )

    def test_ode_constraint_failure_does_not_commit_partial_state(self):
        _, _, state, elements = self.make_state(
            level=(1.0, ValueConstraints(maximum=1.5))
        )
        element_id = elements["level"].identificator.id
        integrator = ODEIntegrator(
            state,
            (element_id,),
            lambda _time, _values: (1.0,),
        )

        with self.assertRaises(ValueError):
            integrator.integrate((0.0, 1.0))

        self.assertEqual(state.read_value(element_id), 1.0)

    def test_deleting_process_cancels_scheduled_execution(self):
        space, system, state, elements = self.make_state(value=(0.0, None))
        trigger = ProcessTrigger(
            space,
            ProcessTriggerKind.INTERVAL,
            interval=0.5,
            initial_delay=0.0,
        )
        action = ProcessAction(
            space,
            ProcessActionKind.SET_STATE_VALUE,
            expression_id=ProcessExpression(
                space,
                ProcessExpressionOperator.CONSTANT,
                value=1.0,
            ).identificator.id,
            state_id=state.identificator.id,
            element_id=elements["value"].identificator.id,
        )
        process = Process(space, system.identificator.id)
        process.add_trigger(trigger.identificator.id)
        process.add_action(action.identificator.id)
        system.suscribe_systemic_description(process.identificator.id)

        system.processes.run_simpy(until=0.1)
        del system.processes[process.identificator.id]
        system.processes.run_simpy(until=1.1)

        self.assertEqual(state.read_value(elements["value"].identificator.id), 1.0)

    def test_calendar_trigger_rejects_naive_datetime(self):
        space = SystemicSpace()
        with self.assertRaises(ValueError):
            ProcessTrigger(
                space,
                ProcessTriggerKind.CALENDAR,
                scheduled_at=datetime(2026, 1, 1),
            )


if __name__ == "__main__":
    unittest.main()
