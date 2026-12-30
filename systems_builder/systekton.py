# ======================
# SYSTEKTON
# ======================

"""
Core System framework for systems building 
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

from core_engine.syphen import System, SystemicSpace, SystemicCategory, Component


class MainBuilder:



    @staticmethod 
    def generate_systemic_space() -> SystemicSpace:
        return SystemicSpace()

    @staticmethod
    def generate_system(systemic_category : SystemicCategory) -> System:
        instance = systemic_category.generate_instance()
        if not isinstance(instance, System):
            raise TypeError("La categoría no describe un System.")
        return instance

    @staticmethod
    def create_components(
        name_lists : list[str], 
        system : UUID) -> None:
        for name in name_lists:
            component = Component(name = name, system = system)
        
