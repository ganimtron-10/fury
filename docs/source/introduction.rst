=====
About
=====

.. meta::
   :description: What FURY is, who it is for and what it can do: a free, open source Python library for GPU accelerated 3D scientific visualization and animation.

Overview
--------

Free Unified Rendering in pYthon is a Python package that provides a minimalistic but powerful API that enables advanced scientific visualization and 3D animations for scientific research.

FURY is a community-driven, open-source, and high-performance scientific visualization library that harnesses the graphics processing unit (GPU) for improved speed, precise interactivity, and visual clarity.

Statement of Need
-----------------

FURY was created to address the growing necessity of high-performance 3D scientific visualization in an easy-to-use API fully compatible with the Pythonic ecosystem. To achieve this FURY takes ideas from CGI (Computer-Generated Imagery) and game engines to then be deployed for usage in everyday research practices.

Mission Statement
-----------------

The purpose of FURY is to make it easier to perform advanced visualizations and animations without compromising performance. We aim to build software that is:

* clearly written
* clearly explained
* a good fit for the underlying ideas
* a natural home for collaboration

We hope that, if we fail to do this, you will let us know and we will try and make it better. An easy way to access the FURY development team is either through our Discord live chat room or in GitHub.

Features
--------

- GPU-accelerated rendering with pygfx and WebGPU.
- NumPy arrays in: meshes, lines, points, volumes, glyphs and streamlines as 3D actors.
- Physically based materials, transparency, lighting and custom shaders.
- Built-in user interface components, such as panels, buttons and sliders.
- Keyframe, camera and timeline animation.
- GPU-based force-directed network visualization.
- Desktop windows with GLFW or Qt, Jupyter notebooks, offscreen snapshots and ImGui controls.
- Mesh loading through `Polyxios <https://polyxios.org/>`_, including ``.obj``, ``.ply``, ``.stl``, ``.vtk`` and ``.vtu``, and glTF scenes.
- Runs on Linux, macOS and Windows. Install it with ``pip install fury``.

Architecture
------------

.. image:: https://github.com/fury-gl/fury-communication-assets/raw/main/fury_paper/architecture.png
	:width: 600
	:alt: FURY Architecture

License
-------

FURY is distributed under the BSD 3 License

Credits
-------

Go to :doc:`Community page <community>` to see who have been involved in the development of FURY.

Bug reports and support
-----------------------

Please report any issues via https://github.com/fury-gl/fury/issues. All types of issues are welcome including bug reports, documentation typos, feature requests and so on.
