from . import exponentiators, hilbert_spaces, plot, utils
from .adjoint import *
from .control import *
from .direct_product import *
from .eig import *
from .exponentiators import *
from .generator import *
from .generic_quasioperators import *
from .hilbert_spaces import *
from .order import *
from .propagator import *
from .tensor import *
from .timestepper import *

# TODO: minor things
#   1. better order reporting
#   2. exponentiators, composition methods, and timesteppers should be plain dataclasses
#   3. control.py naming conventions are bad
#   4. clean up propagator.py
#


# TODO: ROADMAP -- short / medium term
#   1. Time Propagation
#       a. ControlledPropagator should take proper drift + control form ... DONE
#       b. Propagator should compute cost functions ... DONE
#       c. explicit adjoints + checkpointing ... DONE
#       d. utilities / helpers for optimal control ... DONE
#
#   2. Introspection
#       a. validating interface and exp counts (see 6)
#       b. fix path / field semantics ... DONE
#       c. extending count functionality to propagators ... DONE
#
#   3. Eigensolvers
#       a. Polynomial / rational filtering
#       b. Spectrum slicing
#
#   4. Spaces and Spatial Discretizations
#       a. extending current spaces
#           i. operators and state constructors
#       b. new spaces
#           i. Non-rectangular spatial discretizations (e.g. spherical, cylindrical)
#
#   5. Misc Utilities
#       a. Wigner functions
#       b. better plotting / visualization?
#
#   6. Testing / Validation
#       a. Rewrite entire test suite, benchmarking and diagnostic scripts
#       b. Certain runtime tests should instead be static checks (e.g. palindromic split coefficients)
#
#   7. Documentation :/
#       a. docstrings / makedocs
#       b. worked examples
#       c. website
#

# TODO: ROADMAP -- long term
#   1. Nonlinearities + exponential integrators ... IN PROGRESS
#   2. Density matrices
#   3. Open quantum systems / dissipation / Lindbladians
#   4. Dynamic low-rank approximations / tensor trains
#   5. Arbitrary spatial meshes


# TODO: Other misc. ideas / directions / applications
#   1. Kohn-Sham equations, TDFT, and optimal control of these systems
#
#
#
#
#
