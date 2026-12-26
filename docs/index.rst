PySeldonlib
===========

The `Seldon Python bindings <https://github.com/seldon-code/seldon>`_
let us specify who listens to whom and how each opinion changes.
We can load a network or generate one, then run the DeGroot, Deffuant
or activity-driven model on it.

Start with :doc:`install` and :doc:`quickstart`. The
:doc:`examples/degrootmodel` example includes the code for a run.

A DeGroot calculation
---------------------

At each step a person takes a weighted average of the opinions of
their neighbours. For instance, if we give equal weight to two opinions,
0.2 and 0.8, the new value is 0.5. Each person may have a different
set of neighbours and weights.

The network below has 20 people. We start with randomly assigned
connections and opinions between 0 and 1.

.. image:: ../visualisations/ouput_20_agents_10_connections_each/initial.png
   :align: center
   :width: 600px
   :alt: Initial Opinions

We keep the connections fixed and repeat the averaging step.

.. image:: ../visualisations/ouput_20_agents_10_connections_each/final.png
   :align: center
   :width: 600px
   :alt: Final opinions

The opinions in this run converge to a common value. Agreement depends
on the network. Two disconnected groups can settle on different values.

See `Hari Plotter <https://seldon-code.github.io/hari-plotter/>`_ for
ways to examine Seldon output.

Reference
---------

.. bibliography::
   :style: plain

   DeGroot_1974

.. toctree::
   :maxdepth: 1
   :caption: Contents:

   install
   quickstart
   source/reference/index
   examples/index
   contributing.md
   LICENSE.md
