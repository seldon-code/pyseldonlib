Introduction
============
Here we provide a Python interface for opinion dynamics simulations built on the Seldon C++ engine.
The package exposes classes for five opinion dynamics models, compiled from C++ and bound with Pybind11 so simulations run at native speed and return results directly to Python.
Implemented models:

- DeGroot model
- Deffuant model
- Deffuant vector model
- Activity-driven model
- Inertial model