---
jupytext:
  text_representation:
    extension: .md
    format_name: myst
    format_version: 0.13
    jupytext_version: 1.16.4
kernelspec:
  display_name: Python 3
  language: python
  name: python3
---

# DeGroot model (reaching consensus)

+++

We start with 200 agents. Each has ten neighbours. The seed fixes the
initial draw so we can compare runs with different stopping criteria.

```{code-cell} ipython3
from pathlib import Path
from tempfile import TemporaryDirectory

import pyseldonlib
```

Write the opinions every ten steps and keep the initial values as well.

```{code-cell} ipython3
other_settings = pyseldonlib.Other_Settings(
    n_output_agents=10,
    n_output_network=None,
    print_progress=True,
    output_initial=True,
    start_output=1,
    number_of_agents=200,
    connections_per_agent=10,
)
```

The solver stops at the convergence tolerance or at the 1,000-step limit.
The output directory must be new. Here we use a temporary directory for
the files and read the final opinions from the model.

```{code-cell} ipython3
model = pyseldonlib.DeGroot_Model(
    max_iterations=1000,
    convergence_tol=1e-6,
    rng_seed=120,
    other_settings=other_settings,
)
with TemporaryDirectory() as directory:
    model.run(str(Path(directory) / "results"))
opinions = model.agent_opinion()
print(len(opinions), min(opinions), max(opinions))
```

The final opinions output lists the agent count and the two extremes of the
opinion distribution. Their difference tells us how far apart the two
most distant opinions are at the end of this run.
