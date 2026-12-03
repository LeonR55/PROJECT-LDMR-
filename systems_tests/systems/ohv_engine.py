from core_engine.syphen import SystemicSpace, SystemState, System, Component, 


space = SystemicSpace()
engine = System(systemic_space = space, label = "OHV Engine L4")

space.create(engine.identificator.id, engine)

block = Component = (systemic_space = space, label = " Monoblock")
bedplate = Component = (systemic_space = space, label = "BedPlate")

crankshaft = Component(systemic_space = space, label = "Crankshaft")
crankshaft_gear = Component(systemic_space = space, label ="Crankshaft Gear")

camshaft = Component(systemic_space = space, label = "Camshaft")
camshaft_gear = Component(systemic_space = space, label = "Crankshaft Gear")
timing_chain = Component(systemic_space = space, is_system = True, label = "Timing Chain")

piston_1 = Component(systemic_space = space, is_system = True,label = "Piston 1")
piston_2 = Component(systemic_space = space, is_system = True,label = "Piston 2")
piston_3 = Component(systemic_space = space, is_system = True,label = "Piston 3")
piston_4 = Component(systemic_space = space, is_system = True, label = "Piston 4")

cylinder1 = Component(systemic_space = space, label = "Cylinder 1")
cylinder2 = Component(systemic_space = space, label = "Cylinder 2")
cylinder3 = Component(systemic_space = space, label = "Cylinder 3")
cylinder4 = Component(systemic_space = space, label = "Cylinder 4")

carburator = Component(systemic_space = space, is_system = True, label = "Carburator")
intake_manifold = Component(systemic_space = space, label = "Intake Manifold")
exhaust_manifold = Component(systemic_space = space, label = "Exhaust Manifold")

