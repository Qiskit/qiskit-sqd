# This code is a Qiskit project.
#
# (C) Copyright IBM 2026.
#
# This code is licensed under the Apache License, Version 2.0. You may
# obtain a copy of this license in the LICENSE.txt file in the root directory
# of this source tree or at http://www.apache.org/licenses/LICENSE-2.0.
#
# Any modifications or derivative works of this code must retain this
# copyright notice, and modified files need to carry a notice indicating
# that they have been altered from the originals.

"""The coheriq acceleration domain for this package.

This package is a coheriq *domain*: it marks certain functions as candidates for
acceleration and ships a pure-Python default implementation.  An engine (the
``sqd-hpc`` engine defined in this same package) can replace them with a compiled
implementation, selected via ``coheriq.enable_engine`` or the
``QISKIT_SQD_ENGINE`` environment variable.

A candidate whose name starts with an underscore is not part of the
public API, but it is part of the engine API: an engine may override it,
much like a protected member in C++.  A public candidate that validates
its inputs typically delegates to such a private candidate, so an engine
can choose its entry point.  One that validates its own inputs overrides
the public function; one that does not overrides the private function and
inherits the Python checks.  Either way, the engine must pass the test
suite.

The domain lives here rather than in ``__init__.py`` so that the modules defining
candidates can reach it without importing the package they belong to.  This
module imports nothing from the package, which keeps the import graph acyclic.

The domain is deliberately *not* materialized here.  Candidates can only be
registered while it is still under construction, so ``materialize()`` must run
after every module carrying an ``@_acceleration_candidate`` has been imported;
``__init__.py`` owns that call.
"""

from coheriq import AccelerationDomain

_domain = AccelerationDomain("qiskit_sqd", env_prefix="QISKIT_SQD")
_acceleration_candidate = _domain.acceleration_candidate
