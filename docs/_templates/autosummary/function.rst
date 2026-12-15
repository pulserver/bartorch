{{ (fullname | replace("bartorch.", "", 1) if fullname.count(".") > 1 else fullname) | escape | underline }}

.. currentmodule:: {{ module }}

.. autofunction:: {{ objname }}
{% if fullname not in trivial_in_examples %}
.. minigallery:: {{ fullname }}
   :add-heading: Examples using ``{{ objname }}``
{% endif %}
