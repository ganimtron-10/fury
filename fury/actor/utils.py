"""Utility functions for manipulating actors in FURY."""

import numpy as np
from scipy import sparse

from fury.lib import (
    Buffer,
    GfxGroup,
    WorldObject,
    gfx_wgpu,
)
from fury.material import validate_opacity


def set_group_visibility(group, visibility):
    """
    Set the visibility of a group of actors.

    Parameters
    ----------
    group : Group
        The group of actors to set visibility for.
    visibility : tuple or list of bool
        If a single boolean value is provided, it sets the visibility for all
        actors in the group. If a tuple or list is provided, it sets the
        visibility for each actor in the group individually.
    """
    if not isinstance(group, GfxGroup):
        raise TypeError("group must be an instance of Group.")

    if not isinstance(visibility, (tuple, list)):
        group.visible = visibility
        return

    if len(visibility) != len(group.children):
        raise ValueError(
            "Length of visibility must match the number of actors in the group."
        )

    for idx, actor in enumerate(group.children):
        actor.visible = visibility[idx]


def set_group_opacity(group, opacity):
    """
    Set the opacity of the group of actors.

    Parameters
    ----------
    group : Group
        The group of actors to set opacity for.
    opacity : float
        The opacity value to set for the group of actors,
        ranging from 0 (fully transparent) to 1 (opaque).
    """
    if not isinstance(group, GfxGroup):
        raise TypeError("group must be an instance of Group.")

    opacity = validate_opacity(opacity)

    for child in group.children:
        if isinstance(child, GfxGroup) or child.material is not None:
            set_opacity(child, opacity)


def _first_opacity(group):
    """
    Find the opacity of the first descendant with a material.

    Parameters
    ----------
    group : Group
        The group of actors, which may contain nested groups.

    Returns
    -------
    float or None
        The opacity, or None when no descendant has a material.
    """
    for child in group.children:
        if isinstance(child, GfxGroup):
            nested = _first_opacity(child)
            if nested is not None:
                return nested
        elif child.material is not None:
            return child.material.opacity
    return None


def get_group_opacity(group):
    """
    Get the opacity of the first actor with a material in a group.

    Parameters
    ----------
    group : Group
        The group of actors, which may contain nested groups.

    Returns
    -------
    float
        The opacity of the first descendant that has a material, or 1.0 when
        there is none.
    """
    opacity = _first_opacity(group)
    return 1.0 if opacity is None else opacity


def set_opacity(actor, opacity):
    """
    Set the opacity of an actor.

    Parameters
    ----------
    actor : WorldObject
        The actor to set opacity for.
    opacity : float
        The opacity value to set for the actor,
        ranging from 0 (fully transparent) to 1 (opaque).
    """
    if not isinstance(actor, WorldObject):
        raise TypeError("actor must be an instance of WorldObject.")

    if isinstance(actor, GfxGroup):
        set_group_opacity(actor, opacity)
        return

    opacity = validate_opacity(opacity)
    actor.material.opacity = opacity


def validate_slices_group(group):
    """
    Validate the slices in a group.

    Parameters
    ----------
    group : Group
        The group of actors to validate.

    Raises
    ------
    TypeError
        If the group is not an instance of Group.
    ValueError
        If the group is empty or a plane group does not contain three children.
    AttributeError
        If children expose mixed or incomplete slice interfaces.
    """
    if not isinstance(group, GfxGroup):
        raise TypeError("group must be an instance of Group.")

    children = group.children
    if not children:
        raise ValueError("Group must contain at least one child.")
    cross_sections = [hasattr(child, "cross_section") for child in children]
    if all(cross_sections):
        return
    if any(cross_sections):
        raise AttributeError("Every child must expose cross_section.")
    if len(children) != 3:
        raise ValueError(
            f"Plane slice groups must contain exactly 3 children. {len(children)}"
        )
    if not all(
        hasattr(child, "plane") or hasattr(getattr(child, "material", None), "plane")
        for child in children
    ):
        raise AttributeError("Every child must expose a direct or material plane.")


def get_slices(group):
    """
    Get the current positions of the slices.

    Parameters
    ----------
    group : Group
        The group of actors to get the slices from.

    Returns
    -------
    ndarray
        An array containing the current positions of the slices.
    """
    validate_slices_group(group)
    if hasattr(group.children[0], "cross_section"):
        return np.asarray(group.children[0].cross_section)
    return np.asarray(
        [
            (child.plane if hasattr(child, "plane") else child.material.plane)[-1]
            for child in group.children
        ]
    )


def show_slices(group, position):
    """
    Show the slices at the specified position.

    Plane positions include a small offset to avoid boundary issues.

    Parameters
    ----------
    group : Group
        The group of actors to get the slices from.
    position : tuple or list or ndarray
        A tuple containing the positions of the slices in the 3D space.
    """
    validate_slices_group(group)

    if hasattr(group.children[0], "cross_section"):
        for child in group.children:
            child.cross_section = position
    else:
        for i, child in enumerate(group.children):
            if hasattr(child, "plane"):
                a, b, c, _ = child.plane
                child.plane = (a, b, c, position[i] + 1e-3)
            else:
                a, b, c, _ = child.material.plane
                child.material.plane = (a, b, c, position[i] + 1e-3)


def apply_affine_to_group(group, affine):
    """
    Apply a transformation to all actors in a group.

    Parameters
    ----------
    group : Group
        The group of actors to apply the transformation to.
    affine : ndarray, shape (4, 4)
        The transformation to apply to the actors in the group.
    """
    if not isinstance(group, GfxGroup):
        raise TypeError("group must be an instance of Group.")

    if not isinstance(affine, np.ndarray) or affine.shape != (4, 4):
        raise ValueError("affine must be a 4x4 numpy array.")

    for child in group.children:
        apply_affine_to_actor(child, affine)


def apply_affine_to_actor(actor, affine):
    """
    Apply a transformation to an actor.

    Parameters
    ----------
    actor : WorldObject
        The actor to apply the transformation to.
    affine : ndarray, shape (4, 4)
        The transformation to apply to the actor.
    """
    if not isinstance(actor, WorldObject):
        raise TypeError("actor must be an instance of WorldObject.")

    if not isinstance(affine, np.ndarray) or affine.shape != (4, 4):
        raise ValueError("affine must be a 4x4 numpy array.")

    actor.local.state_basis = "matrix"
    actor.local.matrix = affine


def read_buffer(buffer, *, sync_cpu=True):
    """
    Read the contents of a GPU-resident pygfx buffer into a NumPy array.

    Parameters
    ----------
    buffer : Buffer
        The pygfx buffer to read from. It must have been uploaded by a render and
        have ``COPY_SRC`` usage.
    sync_cpu : bool, optional
        Whether to synchronize the CPU data with the GPU data. If True and the
        buffer has a CPU-side data array, it will be updated with the contents of
        the GPU buffer.

    Returns
    -------
    np.ndarray
        The contents of the buffer, shaped and typed like its CPU-side data when
        that exists, otherwise a flat float32 array.

    Raises
    ------
    ValueError
        If ``buffer`` is not a pygfx buffer, or has not been uploaded to the GPU
        yet because nothing has rendered it.
    """
    if not isinstance(buffer, Buffer):
        raise ValueError("Expected a pygfx Buffer instance.")

    gpu_object = buffer._wgpu_object
    if gpu_object is None:
        raise ValueError(
            "The buffer has not been uploaded to the GPU yet; render the scene "
            "before reading it back."
        )

    wgpu_device = gfx_wgpu.get_shared().device
    raw = wgpu_device.queue.read_buffer(gpu_object)
    dtype = buffer.data.dtype if buffer.data is not None else np.float32
    flat = np.frombuffer(raw, dtype=dtype)
    if buffer.data is not None:
        flat = flat[: buffer.data.size].reshape(buffer.data.shape)
    gpu_buffer = flat.copy()

    if sync_cpu and buffer.data is not None:
        np.asarray(buffer.data)[...] = gpu_buffer

    return gpu_buffer


def taubin_smooth(vertices, faces, iterations, *, lam=0.5, mu=-0.53):
    """
    Smooth a polygon mesh with Taubin (shrink-free) Laplacian smoothing.

    Parameters
    ----------
    vertices : ndarray, shape (N, 3)
        Mesh vertices.
    faces : ndarray, shape (M, K)
        Polygon vertex indices, e.g. triangles (K=3) or quads (K=4); each row
        is a closed loop.
    iterations : int
        Number of smoothing passes.
    lam : float, optional
        Positive (shrinking) step.
    mu : float, optional
        Negative (inflating) step, slightly larger in magnitude than ``lam``.

    Returns
    -------
    ndarray, shape (N, 3)
        Smoothed vertices, as a new float64 array.

    Notes
    -----
    Vertices that belong to no face are left unchanged.
    """
    faces = np.asarray(faces)
    n_vertices = len(vertices)
    starts = faces.ravel()
    ends = np.roll(faces, -1, axis=1).ravel()
    adjacency = sparse.coo_matrix(
        (
            np.ones(2 * starts.size),
            (np.concatenate((starts, ends)), np.concatenate((ends, starts))),
        ),
        shape=(n_vertices, n_vertices),
    ).tocsr()
    # Shared edges are summed by tocsr; every neighbor must weigh the same.
    adjacency.data[:] = 1
    degree = np.ravel(adjacency.sum(axis=1))
    isolated = degree == 0
    # A self-loop makes the neighbor mean of an isolated vertex be itself.
    adjacency = adjacency + sparse.diags(isolated.astype(np.float64))
    degree[isolated] = 1
    neighbor_mean = sparse.diags(1 / degree) @ adjacency

    smoothed = np.array(vertices, dtype=np.float64)
    for _ in range(iterations):
        smoothed += lam * (neighbor_mean @ smoothed - smoothed)
        smoothed += mu * (neighbor_mean @ smoothed - smoothed)
    return smoothed
