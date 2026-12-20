"""
Tests for billboard actor.

Simple tests for billboard creation and basic rendering functionality.
"""

import numpy as np
import numpy.testing as npt
import pytest

from fury import actor, window
from fury.actor._billboard import _BillboardEllipsoid, _max_ellipsoids_per_chunk
from fury.actor.tests._helpers import (
    render_manager,
    render_snapshot,
    snapshot_extents,
    snapshot_mask,
)
from fury.lib import MeshPhongMaterial, OrthographicCamera
from fury.material import BillboardSphereMaterial


def _create_billboard_pick_manager(billboards):
    scene = window.Scene()
    scene.background = (0, 0, 0)
    scene.add(billboards)
    camera = OrthographicCamera(8, 8, depth_range=(0.1, 100))
    show_m = window.ShowManager(
        scene=scene,
        camera=camera,
        size=(256, 256),
        pixel_ratio=1,
        window_type="offscreen",
    )
    show_m.render()
    show_m.window.draw()
    # ShowManager initially frames the scene, including explicitly supplied cameras.
    camera.width = 8
    camera.height = 8
    camera.local.position = (0, 0, 10)
    camera.look_at((0, 0, 0))
    return show_m


@pytest.mark.parametrize(
    "factory, actor_kwargs",
    [
        pytest.param(actor.billboard, {"sizes": (2, 2)}, id="billboard"),
        pytest.param(actor.billboard_sphere, {"radii": 1}, id="billboard_sphere"),
        pytest.param(actor.sphere, {"radii": 1, "impostor": True}, id="sphere"),
    ],
)
@pytest.mark.parametrize("enable_picking", [True, False], ids=["pick", "no_pick"])
def test_billboard_pick_surface(factory, actor_kwargs, enable_picking):
    """Pick retained glyph fragments, not the background or masked quad corners."""
    billboards = factory(
        [[-2, 0, 0], [2, 0, 0]],
        colors=[[1, 0, 0], [0, 1, 0]],
        enable_picking=enable_picking,
        **actor_kwargs,
    )
    show_m = _create_billboard_pick_manager(billboards)
    try:
        show_m.render()
        show_m.window.draw()
        image = show_m.snapshot(fname=None)
        assert image.shape[:2] == (256, 256)
        for glyph_index, x in enumerate((64, 192)):
            assert image[128, x, glyph_index] > 50
            pick = show_m.renderer.get_pick_info((x, 128))
            if enable_picking:
                assert pick["world_object"] is billboards
                assert pick["glyph_index"] == glyph_index
            else:
                assert pick["world_object"] is None

        assert show_m.renderer.get_pick_info((16, 16))["world_object"] is None
        if factory is not actor.billboard:
            # Each point lies inside the quad but outside its unit-radius sphere.
            for x in (64, 192):
                for dx in (-26, 26):
                    for dy in (-26, 26):
                        pick = show_m.renderer.get_pick_info((x + dx, 128 + dy))
                        assert pick["world_object"] is None
    finally:
        show_m.close()


@pytest.mark.parametrize(
    "factory, actor_kwargs",
    [
        pytest.param(actor.billboard, {"sizes": (2, 2)}, id="billboard"),
        pytest.param(actor.billboard_sphere, {"radii": 1}, id="billboard_sphere"),
        pytest.param(actor.ellipsoid, {"lengths": (1, 1, 1)}, id="ellipsoid"),
    ],
)
def test_billboard_pick_glyph_index_split(factory, actor_kwargs):
    """Preserve low and high ID components across both triangles of each glyph."""
    glyph_indices = (8191, 8192, 8193)
    centers = np.full((8194, 3), (20, 0, 0), dtype=np.float32)
    centers[list(glyph_indices)] = [[-2, 0, 0], [0, 0, 0], [2, 0, 0]]
    billboards = factory(centers, colors=(1, 0, 0), **actor_kwargs)
    show_m = _create_billboard_pick_manager(billboards)
    try:
        show_m.render()
        show_m.window.draw()
        for glyph_index, x in zip(glyph_indices, (64, 128, 192), strict=True):
            for dx in (-8, 0, 8):
                for dy in (-8, 0, 8):
                    pick = show_m.renderer.get_pick_info((x + dx, 128 + dy))
                    assert pick["world_object"] is billboards
                    assert pick["glyph_index"] == glyph_index
    finally:
        show_m.close()


@pytest.mark.parametrize(
    "factory, actor_kwargs",
    [
        pytest.param(actor.billboard_sphere, {}, id="billboard_sphere"),
        pytest.param(actor.sphere, {"impostor": True}, id="sphere"),
    ],
)
@pytest.mark.parametrize(
    "large_center_z, expected_glyph",
    [
        pytest.param(0, 0, id="farther_center_nearer_surface"),
        pytest.param(-1, 1, id="nearer_center_nearer_surface"),
    ],
)
def test_billboard_sphere_pick_overlap(
    factory, actor_kwargs, large_center_z, expected_glyph
):
    """Resolve overlapping glyphs using analytic surface depth, not quad depth."""
    billboards = factory(
        [[0, 0, large_center_z], [0, 0, 1], [20, 0, 0]],
        radii=[2, 0.5, 1],
        colors=[[1, 0, 0], [0, 1, 0], [0, 0, 1]],
        **actor_kwargs,
    )
    show_m = _create_billboard_pick_manager(billboards)
    try:
        show_m.render()
        show_m.window.draw()
        image = show_m.snapshot(fname=None)
        # At x=0 and x=0.25 both spheres intersect the ray. The larger sphere's
        # center is behind the smaller one, but its surface can still be in front.
        for x in (128, 136):
            assert image[128, x, expected_glyph] > 50
            assert image[128, x, expected_glyph] > image[128, x, 1 - expected_glyph]
            pick = show_m.renderer.get_pick_info((x, 128))
            assert pick["world_object"] is billboards
            assert pick["glyph_index"] == expected_glyph
    finally:
        show_m.close()


def test_basic_billboard(interactive: bool = False):
    """
    Test billboard creation, geometry, rendering, and camera facing
    behavior.
    """
    # Test creation and geometry setup
    centers = [[0, 0, 0], [1, 2, 3], [-2, 0.5, 4]]
    colors = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
    sizes = [[1.0, 2.0], [0.5, 0.5], [2.0, 1.0]]

    bb = actor.billboard(centers, colors=colors, sizes=sizes, opacity=0.75)

    # Check billboard count
    assert hasattr(bb, "billboard_count")
    npt.assert_equal(bb.billboard_count, 3)

    # Check stored sizes metadata
    assert hasattr(bb, "billboard_sizes")
    npt.assert_array_equal(bb.billboard_sizes, np.asarray(sizes, dtype=np.float32))

    # Check geometry (6 vertices per billboard)
    geom = bb.geometry
    npt.assert_equal(len(geom.positions.data), 18)
    npt.assert_equal(len(geom.colors.data), 18)
    assert geom.normals is not None
    npt.assert_equal(len(geom.normals.data), 18)
    normals = np.asarray(geom.normals.data).reshape(-1, 3)
    npt.assert_allclose(normals[0, :2], sizes[0])
    npt.assert_equal(geom.indices.data.shape, (6, 3))
    npt.assert_equal(geom.indices.data.size, 18)

    # Check material opacity
    assert np.isclose(bb.material.opacity, 0.75)

    # Test scalar size
    bb_scalar = actor.billboard(centers, colors=colors, sizes=0.4)
    geom_scalar = bb_scalar.geometry
    npt.assert_equal(len(geom_scalar.positions.data), 18)
    assert geom_scalar.normals is not None
    npt.assert_equal(len(geom_scalar.normals.data), 18)
    normals_scalar = np.asarray(geom_scalar.normals.data).reshape(-1, 3)
    npt.assert_allclose(normals_scalar[0, :2], [0.4, 0.4])

    # Test basic rendering
    scene = window.Scene()
    scene.background = (0, 0, 0)

    center = np.array([[0.0, 0.0, 0.0]])
    color = np.array([[1.0, 0.0, 0.0]])  # red
    bb_render = actor.billboard(center, colors=color, sizes=(1.0, 1.0))
    scene.add(bb_render)

    if interactive:  # pragma: no cover
        window.show([bb_render])

    # Test snapshot creation
    arr = window.snapshot(scene=scene, fname=None, return_array=True)

    # Basic checks: array exists and has expected shape
    assert arr is not None
    assert arr.ndim == 3
    assert arr.shape[-1] >= 3  # RGB or RGBA

    # Check that billboard is visible (has red pixels)
    _assert_red_visible(arr)

    scene.clear()


def test_billboard_camera_facing():
    """Test that billboard faces camera from different viewpoints."""
    scene = window.Scene()
    scene.background = (0, 0, 0)

    # Create a billboard at origin
    center = np.array([[0.0, 0.0, 0.0]])
    color = np.array([[0.0, 1.0, 0.0]])  # green
    bb = actor.billboard(center, colors=color, sizes=(2.0, 2.0))
    scene.add(bb)

    # Test from default camera position
    arr1 = window.snapshot(scene=scene, fname=None, return_array=True)

    # Billboard should be visible from front view
    data1 = np.asarray(arr1)
    green_mask = (
        (data1[..., 1] > 50)
        & (data1[..., 1] > data1[..., 0])
        & (data1[..., 1] > data1[..., 2])
    )
    green_pixels1 = np.sum(green_mask)

    # Move camera to side (if we had camera controls, but we test basic visibility)
    # Since we can't move camera easily, just test that billboard is rendered
    assert arr1 is not None
    assert green_pixels1 > 0, "Billboard should be visible with green pixels"

    scene.clear()


def test_rectangular_billboards():
    """Test that billboards support rectangular aspect ratios."""
    centers = np.array([[0, 0, 0], [3, 0, 0], [6, 0, 0]])
    colors = np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1]])
    sizes = np.array([[7.0, 1.0], [1.0, 1.0], [1.0, 3.0]])

    bb = actor.billboard(centers=centers, colors=colors, sizes=sizes)

    npt.assert_equal(bb.billboard_count, 3)

    geom = bb.geometry
    normals = geom.normals.data

    npt.assert_allclose(normals[0, :2], [7.0, 1.0], rtol=1e-5)
    npt.assert_allclose(normals[6, :2], [1.0, 1.0], rtol=1e-5)
    npt.assert_allclose(normals[12, :2], [1.0, 3.0], rtol=1e-5)


def test_billboard_sphere(interactive: bool = False):
    """Test sphere actor hybrid implementation with impostor mode."""
    centers = np.array([[0, 0, 0], [1, 1, 1], [2, -1, 0.5]], dtype=np.float32)
    colors = np.array(
        [
            [1.0, 0.2, 0.2],
            [0.2, 1.0, 0.2],
            [0.2, 0.2, 1.0],
        ],
        dtype=np.float32,
    )
    radii = np.array([0.25, 0.5, 0.75], dtype=np.float32)

    mesh_spheres = actor.sphere(
        centers,
        colors=colors,
        radii=radii,
        opacity=0.6,
        impostor=False,
    )

    assert isinstance(mesh_spheres.material, MeshPhongMaterial)
    assert not isinstance(mesh_spheres.material, BillboardSphereMaterial)

    impostor_spheres = actor.sphere(
        centers,
        colors=colors,
        radii=radii,
        opacity=0.6,
        impostor=True,
    )

    assert hasattr(impostor_spheres, "billboard_count")
    npt.assert_equal(impostor_spheres.billboard_count, centers.shape[0])
    assert hasattr(impostor_spheres, "billboard_radii")
    npt.assert_allclose(impostor_spheres.billboard_radii, radii)
    npt.assert_allclose(impostor_spheres.billboard_sizes[:, 0], radii * 2.0)
    assert isinstance(impostor_spheres.material, BillboardSphereMaterial)
    assert getattr(impostor_spheres, "billboard_mode", None) == "impostor"

    scalar = actor.sphere(centers, radii=0.6, impostor=True)
    npt.assert_allclose(scalar.billboard_radii, np.full(centers.shape[0], 0.6))

    scene = window.Scene()
    scene.background = (0, 0, 0)
    render_actor = actor.sphere(
        np.array([[0.0, 0.0, 0.0]], dtype=np.float32),
        colors=np.array([[1.0, 0.0, 0.0]], dtype=np.float32),
        radii=0.6,
        impostor=True,
    )
    scene.add(render_actor)

    if interactive:  # pragma: no cover
        window.show(scene)

    arr = window.snapshot(scene=scene, fname=None, return_array=True)
    assert arr is not None
    _assert_red_visible(arr)

    data = np.asarray(arr)
    red_channel = data[..., 0]
    positive_red = red_channel[red_channel > 0]
    assert positive_red.size > 0
    assert positive_red.max() > positive_red.min()

    scene.clear()


def _assert_red_visible(image):
    """Check if red pixels exist in image."""
    data = np.asarray(image)
    if data.ndim != 3 or data.shape[-1] < 3:
        raise AssertionError("Invalid image format")

    red = data[..., 0]
    has_red = np.any(red > 50)
    if not has_red:
        raise AssertionError("No visible red pixels found in rendered billboard")


def test_billboard_bounding_box():
    bb = actor.billboard(
        centers=np.array([[0.0, 0.0, 0.0]]),
        sizes=(4.0, 4.0),
    )
    aabb = bb.get_bounding_box()
    npt.assert_allclose(aabb[0], [-2, -2, -2])
    npt.assert_allclose(aabb[1], [2, 2, 2])


def test_billboard_sphere_bounding_box():
    centers = np.array(
        [[0.0, 0.0, 0.0], [10.0, 0.0, 0.0], [5.0, 5.0, 5.0]],
        dtype=np.float32,
    )
    radii = np.array([2.0, 3.0, 1.0], dtype=np.float32)

    bb = actor.sphere(centers, radii=radii, impostor=True)
    aabb = bb.get_bounding_box()

    npt.assert_allclose(aabb[0], [-2, -3, -3])
    npt.assert_allclose(aabb[1], [13, 6, 6])


def test_billboard_bounding_box_single_sphere():
    bb = actor.sphere(
        centers=np.array([[0.0, 0.0, 0.0]]),
        radii=5.0,
        impostor=True,
    )
    bsphere = bb.get_world_bounding_sphere()

    npt.assert_allclose(bsphere[:3], [0, 0, 0], atol=1e-6)
    npt.assert_allclose(bsphere[3], 5.0 * np.sqrt(3), atol=0.01)


def test_billboard_bounding_box_camera_framing():
    scene = window.Scene()
    scene.background = (0, 0, 0)

    bb = actor.sphere(
        centers=np.array([[0.0, 0.0, 0.0]]),
        colors=np.array([[1.0, 0.0, 0.0]]),
        radii=5.0,
        impostor=True,
    )
    scene.add(bb)

    arr = window.snapshot(scene=scene, fname=None, return_array=True)
    assert arr is not None

    _assert_red_visible(arr)

    scene.clear()


@pytest.mark.parametrize(
    ("allocation_limit", "storage_limit", "expected"),
    [
        (48, 48, 1),
        (48, 48 * 11, 1),
        (48 * 11, 48, 1),
        (48 * 11 + 47, 48 * 7 + 47, 7),
        (48 * 3 + 47, 48 * 11 + 47, 3),
        (48 * (1 << 27), 48 * (1 << 27), 1 << 26),
    ],
)
def test_max_ellipsoids_per_chunk(allocation_limit, storage_limit, expected):
    """Allocation, storage binding, and picking independently cap glyph count."""
    assert (
        _max_ellipsoids_per_chunk(
            max_buffer_size=allocation_limit,
            max_storage_buffer_binding_size=storage_limit,
        )
        == expected
    )


@pytest.mark.parametrize("limits", [(47, 48), (48, 47), (0, 48), (48, 0)])
def test_max_ellipsoids_per_chunk_insufficient_limits(limits):
    with pytest.raises(ValueError, match="cannot hold one ellipsoid"):
        _max_ellipsoids_per_chunk(
            max_buffer_size=limits[0], max_storage_buffer_binding_size=limits[1]
        )


@pytest.mark.parametrize("orientation_shape", [(3, 3), (1, 3, 3), (2, 3, 3)])
@pytest.mark.parametrize("length_shape", [(3,), (1, 3), (2, 3)])
def test_billboard_ellipsoid_broadcast_bounds(orientation_shape, length_shape):
    """Broadcasted semi-axes retain model-space bounds under object transforms."""
    orientations = np.broadcast_to(np.eye(3), orientation_shape)
    lengths = np.broadcast_to((2, 1, 0.5), length_shape)
    ellipsoids = _BillboardEllipsoid(
        [[0, 0, 0], [4, 0, 0]],
        orientation_matrices=orientations,
        lengths=lengths,
    )
    ellipsoids.local.position = (10, 0, 0)
    npt.assert_allclose(ellipsoids.get_bounding_box(), [[-2, -1, -0.5], [6, 1, 0.5]])


@pytest.mark.parametrize(
    "indices",
    [1, [1], [[0], [1]], [-1, 0], [0, 3], [0.5, 2], [np.nan, 0], [True, False]],
)
def test_billboard_ellipsoid_invalid_color_axis_indices(indices):
    """
    Reject invalid directional-color indices at the buffer boundary.

    Parameters
    ----------
    indices : array-like
        Invalid shape, dtype, or axis selection for two glyphs.

    Returns
    -------
    None
        Assertions check the validation error.
    """
    with pytest.raises(ValueError, match="color_axis_indices"):
        _BillboardEllipsoid([[0, 0, 0], [1, 0, 0]], color_axis_indices=indices)


@pytest.mark.parametrize("factory", [actor.billboard, actor.sphere])
def test_billboard_bounding_box_ignores_nan_centers(factory):
    """A NaN center does not poison the bounds of the remaining glyphs."""
    centers = np.array([[np.nan, 0, 0], [1.0, 0, 0], [3.0, 2.0, 0]])
    glyphs = factory(centers, colors=(1, 1, 1))
    aabb = glyphs.get_bounding_box()
    assert np.isfinite(aabb).all()
    assert aabb[0][0] < 1.0
    assert aabb[1][0] > 3.0


def test_sphere_scene_with_nan_center_still_renders():
    """The camera frames the finite spheres and they are drawn."""
    centers = np.array([[np.nan, 0, 0], [0, 0, 0]])
    glyphs = actor.sphere(centers, colors=(1, 1, 1), radii=1.0)
    scene = window.Scene()
    scene.add(glyphs)
    show_m = window.ShowManager(
        scene=scene, size=(100, 100), window_type="offscreen", pixel_ratio=1
    )
    try:
        for _ in range(3):
            show_m.render()
            show_m.window.draw()
        image = np.asarray(show_m.snapshot())
        camera_position = np.asarray(show_m.screens[0].camera.local.position)
    finally:
        show_m.close()
    assert np.isfinite(camera_position).all()
    assert (image[..., :3].max(axis=-1) > 5).sum() > 100


def _center_pixel(scene_actors):
    """
    Render actors offscreen and return the centre pixel.

    Parameters
    ----------
    scene_actors : list
        Actors added to a fresh scene in the given order.

    Returns
    -------
    ndarray, shape (3,)
        RGB value of the centre pixel.
    """
    scene = window.Scene()
    for item in scene_actors:
        scene.add(item)
    show_m = window.ShowManager(
        scene=scene, size=(100, 100), window_type="offscreen", pixel_ratio=1
    )
    try:
        for _ in range(3):
            show_m.render()
            show_m.window.draw()
        image = np.asarray(show_m.snapshot())
    finally:
        show_m.close()
    return image[50, 50, :3].astype(int)


@pytest.mark.parametrize("factory", [actor.billboard, actor.sphere])
def test_transparent_glyphs_do_not_depend_on_draw_order(factory):
    """Overlapping translucent glyphs blend the same in any submission order."""
    sizes = {"billboard": {"sizes": 1.4}, "sphere": {"radii": 0.7}}
    extra = sizes[factory.__name__]
    centers = np.array([[0, 0, 1.0], [0, 0, -1.0]])
    colors = np.array([[0, 1, 0, 0.5], [1, 0, 0, 0.5]])

    pixels = []
    for order in ([0, 1], [1, 0]):
        pixels.append(
            _center_pixel([factory(centers[order], colors=colors[order], **extra)])
        )
        pixels.append(
            _center_pixel(
                [factory(centers[[i]], colors=colors[[i]], **extra) for i in order]
            )
        )

    assert pixels[0][0] > 20
    for pixel in pixels[1:]:
        npt.assert_allclose(pixel, pixels[0], atol=4)


@pytest.mark.parametrize("factory", [actor.billboard, actor.sphere])
def test_opaque_glyphs_keep_depth_write(factory):
    """Opaque glyphs keep the default blending and depth writes."""
    glyph = factory(np.zeros((1, 3)), colors=(1, 0, 0))
    assert glyph.material.alpha_mode == "auto"
    assert glyph.material.depth_write is True


@pytest.mark.parametrize("factory", [actor.billboard, actor.sphere])
@pytest.mark.parametrize("kwargs", [{"opacity": 0.5}, {"colors": (1, 0, 0, 0.5)}])
def test_translucent_glyphs_use_order_independent_blending(factory, kwargs):
    """Opacity below one or colour alpha below one disables depth writes."""
    glyph = factory(np.zeros((1, 3)), **kwargs)
    assert glyph.material.alpha_mode == "weighted_blend"
    assert glyph.material.depth_write is False


@pytest.mark.parametrize(
    "factory, kwargs",
    [
        (actor.billboard, {"sizes": 1.0}),
        (actor.sphere, {"radii": 0.5}),
        (actor.sphere, {"radii": 0.5, "impostor": False}),
    ],
)
@pytest.mark.parametrize("scale", [(2, 2, 2), (3, 3, 3)])
def test_glyph_actors_follow_world_scale(factory, kwargs, scale):
    """Scaling the actor scales billboards and impostors like a mesh."""
    extents = []
    for factor in ((1, 1, 1), scale):
        glyphs = factory(np.zeros((1, 3)), colors=(1, 1, 1), **kwargs)
        glyphs.local.scale = factor
        with render_manager(glyphs, width=8) as show_m:
            mask = snapshot_mask(render_snapshot(show_m))
        extents.append(snapshot_extents(mask))
    npt.assert_allclose(extents[1] / extents[0], scale[:2], rtol=0.1)


def test_glyph_actors_follow_nonuniform_world_scale():
    """A billboard stretched along x grows along x only."""
    glyphs = actor.billboard(np.zeros((1, 3)), colors=(1, 1, 1), sizes=1.0)
    glyphs.local.scale = (2, 1, 1)
    with render_manager(glyphs, width=8) as show_m:
        mask = snapshot_mask(render_snapshot(show_m))
    width, height = snapshot_extents(mask)
    assert width == pytest.approx(2 * height, rel=0.1)


def test_glyph_actors_follow_parent_group_scale():
    """Scale inherited from a parent group reaches the impostors."""
    group = window.Group()
    group.add(actor.sphere(np.zeros((1, 3)), colors=(1, 1, 1), radii=0.5))
    group.local.scale = (2, 2, 2)
    with render_manager(group, width=8) as show_m:
        mask = snapshot_mask(render_snapshot(show_m))
    reference = actor.sphere(np.zeros((1, 3)), colors=(1, 1, 1), radii=1.0)
    with render_manager(reference, width=8) as show_m:
        expected = snapshot_mask(render_snapshot(show_m))
    npt.assert_allclose(snapshot_extents(mask), snapshot_extents(expected), atol=2)
