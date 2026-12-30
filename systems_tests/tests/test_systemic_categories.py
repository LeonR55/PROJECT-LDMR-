import unittest

from core_engine.syphen import (
    CategoryCompositionValidator,
    CategoryGraphBuilder,
    CategoryParameterResolver,
    Component,
    CategoryConstraint,
    System,
    SystemicCategory,
    SystemicProperty,
    SystemicSpace,
    SystemRelation,
    SystemStructure,
    VariableElement,
)


class SystemicCategoryTests(unittest.TestCase):
    def test_component_category_clones_layout_and_isolates_instance_values(self):
        space = SystemicSpace()
        component = Component(space, label="Source")
        level = VariableElement(space, "level", 2.0)
        component.system_state.add_element(level.identificator.id)
        component.systemic_semantic_state.add_property(
            SystemicProperty("material", "steel")
        )
        category = SystemicCategory(component, label="Mechanical component")
        self.assertIsInstance(category.instance_builder, CategoryGraphBuilder)
        self.assertIsInstance(category.parameter_resolver, CategoryParameterResolver)
        self.assertIsInstance(
            category.composition_validator,
            CategoryCompositionValidator,
        )

        target_space = SystemicSpace()
        instance = Component.from_category(
            category,
            systemic_space=target_space,
            label="Copy",
        )

        self.assertIsInstance(instance, Component)
        self.assertIs(instance.category, category)
        self.assertNotEqual(
            instance.identificator.id,
            component.identificator.id,
        )
        self.assertNotEqual(
            instance.system_state.identificator.id,
            component.system_state.identificator.id,
        )
        self.assertIs(
            target_space.get(instance.identificator.id),
            instance,
        )
        copied_level = next(iter(instance.system_state.elements.values()))
        instance.system_state.set_value(copied_level.identificator.id, 5.0)
        self.assertEqual(component.system_state.read_value(level.identificator.id), 2.0)
        self.assertEqual(instance.systemic_semantic_state.access_state["material"], "steel")
        instance.systemic_semantic_state.set_value("material", "aluminum")
        self.assertEqual(
            component.systemic_semantic_state.access_state["material"],
            "steel",
        )
        category.validate(instance)

    def test_system_category_rebuilds_structure_with_fresh_references(self):
        space = SystemicSpace()
        system = System(space, label="Source system")
        component = Component(space)
        connected_component = Component(space)
        structure = SystemStructure(space)
        structure.add_component(component.identificator.id)
        structure.add_component(connected_component.identificator.id)
        relation = SystemRelation(
            space,
            component.identificator.id,
            connected_component.identificator.id,
        )
        structure.add_relation(relation.identificator.id)
        system.suscribe_systemic_description(structure.identificator.id)
        system.processes._runtime._simulation_time = 17.0
        category = SystemicCategory(system)

        instance = System.from_category(category)

        self.assertIsInstance(instance, System)
        copied_structure = next(iter(instance.structures.values()))
        copied_component = next(iter(copied_structure.components.values()))
        copied_relation = next(iter(copied_structure.relations.values()))
        self.assertNotEqual(instance.identificator.id, system.identificator.id)
        self.assertNotEqual(
            copied_structure.identificator.id,
            structure.identificator.id,
        )
        self.assertNotEqual(
            copied_component.identificator.id,
            component.identificator.id,
        )
        self.assertNotEqual(
            copied_relation.identificator.id,
            relation.identificator.id,
        )
        self.assertIn(copied_relation.source_id, copied_structure.nodes)
        self.assertIn(copied_relation.target_id, copied_structure.nodes)
        self.assertEqual(copied_structure.system_id, instance.identificator.id)
        self.assertEqual(
            set(copied_structure.topology.nodes),
            set(copied_structure.nodes),
        )
        self.assertEqual(len(copied_structure.nodes), 2)
        self.assertEqual(instance.processes.simulation_time, 0.0)
        category.validate(instance)

    def test_semantic_property_rejects_wrong_value_type(self):
        space = SystemicSpace()
        component = Component(space)
        component.systemic_semantic_state.add_property(
            SystemicProperty("capacity", 4)
        )
        category = SystemicCategory(component)
        instance = category.instantiate()

        with self.assertRaises(TypeError):
            instance.systemic_semantic_state.set_value("capacity", "large")

    def test_category_rejects_composition_changes(self):
        space = SystemicSpace()
        component = Component(space)
        category = SystemicCategory(component)
        instance = category.instantiate()
        extra = VariableElement(space, "extra", 1.0)
        instance.system_state.add_element(extra.identificator.id)

        with self.assertRaises(ValueError):
            category.validate(instance)

    def test_category_constraints_and_parameters(self):
        space = SystemicSpace()
        component = Component(space)
        level = VariableElement(space, "level", 2.0)
        component.system_state.add_element(level.identificator.id)
        category = SystemicCategory(
            component,
            constraints={
                "state_elements": CategoryConstraint(
                    minimum=1,
                    maximum=2,
                    required_names=("level",),
                    allowed_types=(VariableElement,),
                )
            },
        )

        instance = category.instantiate(parameters={"state.level": 7.0})
        instance_level = next(iter(instance.system_state.elements.values()))
        self.assertEqual(
            instance.system_state.read_value(instance_level.identificator.id),
            7.0,
        )

        extra = VariableElement(space, "extra", 1.0)
        instance.system_state.add_element(extra.identificator.id)
        category.validate(instance)
        too_many = VariableElement(space, "overflow", 1.0)
        instance.system_state.add_element(too_many.identificator.id)
        with self.assertRaises(ValueError):
            category.validate(instance)


if __name__ == "__main__":
    unittest.main()
