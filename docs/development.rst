Development
===========

Every implementation phase has a plan in ``AGENTS/PLANS/active``. New domain
behavior is introduced with pytest coverage in the same change. Tests should
use tiny synthetic fixtures and must not require generated structure datasets.

The required local checks are::

   python -m pytest
   sphinx-build -W -b html docs docs/_build/html

When a phase is complete, its plan records the passing tests and is moved to
``AGENTS/PLANS/finished``.
