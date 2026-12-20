"""UI context module."""

import logging
from weakref import WeakSet

import numpy as np


class UIContextClass:
    """Manage global UI context."""

    _instance = None
    max_layout_passes = 10
    _warned_layouts_queued = False

    def __new__(cls):
        """
        Handle instance creation for the UI context singleton.

        Returns
        -------
        UIContextClass
            The single, shared instance of `UIContextClass`.
        """
        if cls._instance is None:
            cls._instance = super(UIContextClass, cls).__new__(cls)
            cls._instance._initialized = False
        return cls._instance

    def __init__(self):
        """Initialize the UIContext singleton."""
        if self._initialized:
            return
        self._hot_ui = None
        self._active_ui = None
        self._canvas_size = np.array([800, 800])
        self._z_max = 1
        self._z_min = -1
        self._dirty_layouts = WeakSet()
        self._initialized = True

    @property
    def hot_ui(self):
        """
        Get the currently hot UI element.

        Returns
        -------
        UI or None
            UI element that is currently hot, or `None` if no element is hot.
        """
        return self._hot_ui

    @hot_ui.setter
    def hot_ui(self, element):
        """
        Set the currently hot UI element.

        Parameters
        ----------
        element : UI or None
            UI element that is currently hot, or `None` if no element is hot.
        """
        self._hot_ui = element

    def request_layout(self, element):
        """
        Queue a UI element whose layout must be solved before the next frame.

        Parameters
        ----------
        element : UI
            The root of a layout tree that changed.
        """
        self._dirty_layouts.add(element)

    def flush_layouts(self):
        """
        Solve every queued layout.

        Solving a layout can queue another one, so the queue is solved in
        passes, at most ``max_layout_passes`` of them. Layouts still queued
        after that stay queued for the next frame and a warning is logged, so
        layouts that keep dirtying each other cannot hang a frame. The warning
        is logged once until the queue empties again.

        A layout that raises does not stop the others: every queued layout is
        solved, then the first error is raised and the rest are logged.
        """
        errors = []
        for _ in range(self.max_layout_passes):
            if not self._dirty_layouts:
                break
            elements = list(self._dirty_layouts)
            self._dirty_layouts.clear()
            for element in elements:
                try:
                    element.update_layout()
                except Exception as error:
                    errors.append(error)
        if not self._dirty_layouts:
            self._warned_layouts_queued = False
        elif not self._warned_layouts_queued:
            self._warned_layouts_queued = True
            logging.warning(
                "Layouts are still queued after %d passes; they are solved on "
                "the next frame.",
                self.max_layout_passes,
            )
        for error in errors[1:]:
            logging.error("Layout failed.", exc_info=error)
        if errors:
            raise errors[0]

    @property
    def active_ui(self):
        """
        Get the currently active UI element.

        Returns
        -------
        UI or None
            UI element that is currently active, or `None` if no element is active.
        """
        return self._active_ui

    @active_ui.setter
    def active_ui(self, element):
        """
        Set the currently active UI element.

        Parameters
        ----------
        element : UI or None
            UI element that is currently active, or `None` if no element is active.
        """
        self._active_ui = element

    @property
    def canvas_size(self):
        """
        Get the current size of the rendering canvas in pixels.

        Returns
        -------
        numpy.ndarray
            Canvas `(width, height)` dimensions.
        """
        return self._canvas_size

    @canvas_size.setter
    def canvas_size(self, size):
        """
        Set the current size of the rendering canvas in pixels.

        Parameters
        ----------
        size : (int, int)
            Canvas `(width, height)` dimensions.
        """
        size = np.array(size)
        if not np.array_equal(self._canvas_size, size):
            self._canvas_size = size

    @property
    def z_order_bounds(self):
        """
        Get the minimum and maximum Z-order values in the UI.

        Returns
        -------
        numpy.ndarray
            Z-order bounds `[z_min, z_max]`.
        """
        return np.array([self._z_min, self._z_max])

    @z_order_bounds.setter
    def z_order_bounds(self, z_order):
        """
        Update the minimum or maximum active Z-order values in the UI.

        Parameters
        ----------
        z_order : int
            Z-order value of a UI.
        """
        self._z_min = min(self._z_min, z_order)
        self._z_max = max(self._z_max, z_order)


UIContext = UIContextClass()
