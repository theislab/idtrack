.. rst-class:: idtrack-home

=======
IDTrack
=======

.. image:: _logo/logo.svg
   :class: only-light idtrack-logo
   :alt: IDTrack

.. image:: _logo/logo_white.svg
   :class: only-dark idtrack-logo
   :alt: IDTrack

.. rst-class:: idtrack-lede

|description|

.. include:: ../README.rst
   :start-after: .. The documentation's first page (docs/index.rst) includes this file from here on.

Start here
----------

* :doc:`installation`, then the :doc:`usage`: your first conversions in a few minutes; :doc:`graphs`: getting the
  graph of an organism by its name.
* :doc:`concepts`: the two questions IDTrack answers, what an answer means and how it was decided; :doc:`reading`: how
  a typed string is read; :doc:`notes`: what each answer says in words; :doc:`glossary`: every word of every output,
  defined once.
* :doc:`limitations`: when an answer can be wrong or missing, with how often it matters; :doc:`comparison`: IDTrack
  beside the other tools, on the same lines.
* :doc:`cli`, :doc:`organisms`, :doc:`releases`, :doc:`databases`, :doc:`performance`.
* :doc:`dating` (gene lists read from files, and the release they were written at), :doc:`joining` (two lists joined,
  with a report of every exact join), :doc:`crosswalks` (what became of every gene id of a release),
  :doc:`vocabularies` (a dataset onto a model's vocabulary), :doc:`harmonization` (``.h5ad`` datasets onto one
  release), :doc:`genes` (a gene id's whole life over the releases).
* :doc:`tutorials`: notebooks from the two questions to the externals configuration.
* :doc:`reference/index`: every public class and function; :doc:`changes`: what changed, and what a user of an
  earlier version must do.

.. toctree::
   :maxdepth: 2
   :caption: Using IDTrack
   :hidden:

   installation
   usage
   cli
   tutorials

.. toctree::
   :maxdepth: 2
   :caption: Understanding the answers
   :hidden:

   concepts
   notes
   reading
   glossary
   limitations
   comparison

.. toctree::
   :maxdepth: 2
   :caption: Topics
   :hidden:

   organisms
   releases
   dating
   databases
   harmonization
   joining
   crosswalks
   genes
   vocabularies
   performance

.. toctree::
   :maxdepth: 2
   :caption: Reference
   :hidden:

   reference/index
   changes
   contributing
   authors
   code_of_conduct

Indices and tables
------------------
* :ref:`genindex`
* :ref:`modindex`
* :ref:`search`
