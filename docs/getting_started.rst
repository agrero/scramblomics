Getting started
===============

The project is designed to run in a micromamba development environment. Sphinx
is a development dependency in that environment; it does not require a
separate environment.

Install the package with its test and documentation extras, then run::

   python -m pip install -e '.[test,docs]'
   python -m pytest
   sphinx-build -W -b html docs docs/_build/html

Install ``.[storage,secondary-structure]`` in an analysis environment and
``.[prediction]`` in a model-enabled environment when those optional stages are
needed.

The public Python package is intentionally importable without CUDA, ESMFold,
or other GPU-only dependencies. Those dependencies belong to the prediction
execution path and should be installed only in environments that run it.
Environment installation
------------------------

The repository includes ``environment.yml`` for creating the project
environment, including ESMFold, storage, secondary-structure, documentation,
and test dependencies. From the repository root, run::

    micromamba create -f environment.yml

If an Expanse module provides the site-supported CUDA-enabled PyTorch build,
load that module first and remove the ``torch`` entry from the environment
file before creating the environment. Then verify the allocation with::

    micromamba run -n protein_scramble python -c \
        "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.device_count())"

The editable project install means changes transferred to the checkout are
immediately visible inside the environment.
