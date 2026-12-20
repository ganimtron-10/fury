import numpy as np
import pytest

from fury import actor
from fury.actor.tests._helpers import (
    assert_rejects_pbr_params_on_phong,
    assert_supports_pbr,
    validate_actors,
)


def test_box():
    centers = np.array([[0, 0, 0]])
    colors = np.array([[1, 0, 0]])
    validate_actors(centers=centers, colors=colors, actor_type="box")


def test_frustum():
    centers = np.array([[0, 0, 0]])
    colors = np.array([[1, 0, 0]])
    validate_actors(centers=centers, colors=colors, actor_type="frustum")


def test_tetrahedron():
    centers = np.array([[0, 0, 0]])
    colors = np.array([[1, 0, 0]])
    validate_actors(centers=centers, colors=colors, actor_type="tetrahedron")


def test_icosahedron():
    centers = np.array([[0, 0, 0]])
    colors = np.array([[1, 0, 0]])
    validate_actors(centers=centers, colors=colors, actor_type="icosahedron")


def test_rhombicuboctahedron():
    centers = np.array([[0, 0, 0]])
    colors = np.array([[1, 0, 0]])
    validate_actors(centers=centers, colors=colors, actor_type="rhombicuboctahedron")


def test_triangularprism():
    centers = np.array([[0, 0, 0]])
    colors = np.array([[1, 0, 0]])
    validate_actors(centers=centers, colors=colors, actor_type="triangularprism")


def test_pentagonalprism():
    centers = np.array([[0, 0, 0]])
    colors = np.array([[1, 0, 0]])
    validate_actors(centers=centers, colors=colors, actor_type="pentagonalprism")


def test_octagonalprism():
    centers = np.array([[0, 0, 0]])
    colors = np.array([[1, 0, 0]])
    validate_actors(centers=centers, colors=colors, actor_type="octagonalprism")


def test_superquadric():
    centers = np.array([[0, 0, 0]])
    colors = np.array([[1, 0, 0]])
    validate_actors(centers=centers, colors=colors, actor_type="superquadric")


POLYHEDRON_PBR_ACTORS = [
    "box",
    "frustum",
    "tetrahedron",
    "icosahedron",
    "rhombicuboctahedron",
    "triangularprism",
    "pentagonalprism",
    "octagonalprism",
    "superquadric",
]


@pytest.mark.parametrize("actor_name", POLYHEDRON_PBR_ACTORS)
@pytest.mark.parametrize("mesh_material", ["standard", "physical"])
def test_polyhedron_actors_support_pbr(actor_name, mesh_material):
    assert_supports_pbr(actor_name, mesh_material)


@pytest.mark.parametrize("actor_name", POLYHEDRON_PBR_ACTORS)
def test_polyhedron_actors_reject_pbr_params_on_phong(actor_name):
    assert_rejects_pbr_params_on_phong(actor_name)


@pytest.mark.parametrize("n_centers", [2, 3, 4])
def test_box_tuple_scales_are_per_axis_for_any_center_count(n_centers):
    centers = np.zeros((n_centers, 3))
    centers[:, 0] = np.arange(n_centers) * 10.0
    box = actor.box(centers, scales=(4, 1, 1))
    verts = box.geometry.positions.data.reshape(n_centers, -1, 3)
    extents = verts.max(axis=1) - verts.min(axis=1)
    np.testing.assert_allclose(extents, np.tile([4, 1, 1], (n_centers, 1)), atol=1e-5)


def test_box_array_scales_are_per_instance():
    centers = np.zeros((3, 3))
    box = actor.box(centers, scales=np.array([1.0, 2.0, 3.0]))
    verts = box.geometry.positions.data.reshape(3, -1, 3)
    extents = verts.max(axis=1) - verts.min(axis=1)
    np.testing.assert_allclose(extents, [[1] * 3, [2] * 3, [3] * 3], atol=1e-5)


def test_box_rejects_wrong_length_scales():
    with pytest.raises(ValueError, match="scales"):
        actor.box(np.zeros((3, 3)), scales=np.ones(2))


@pytest.mark.parametrize(
    "factory",
    [actor.box, actor.cylinder, lambda c: actor.sphere(c, impostor=False)],
    ids=["box", "cylinder", "sphere"],
)
@pytest.mark.parametrize(
    "centers,expected",
    [
        ([[1, 2, 3]], [[1, 2, 3]]),
        (np.array([1.0, 2.0, 3.0]), [[1, 2, 3]]),
        (((0, 0, 0), (2, 2, 2)), [[0, 0, 0], [2, 2, 2]]),
    ],
    ids=["list", "single-point", "tuple"],
)
def test_actors_accept_array_like_centers(factory, centers, expected):
    obj = factory(centers)
    expected = np.asarray(expected, dtype=float)
    assert obj.prim_count == len(expected)
    verts = obj.geometry.positions.data.reshape(len(expected), -1, 3)
    np.testing.assert_allclose(verts.mean(axis=1), expected, atol=0.6)


def test_box_array_of_three_scales_with_two_centers_is_per_axis():
    box = actor.box(np.array([[0, 0, 0], [10, 0, 0]]), scales=np.array([4, 1, 1]))
    verts = box.geometry.positions.data.reshape(2, -1, 3)
    extents = verts.max(axis=1) - verts.min(axis=1)
    np.testing.assert_allclose(extents, [[4, 1, 1]] * 2, atol=1e-5)


@pytest.mark.parametrize("factory", [actor.box, actor.cylinder])
def test_repeat_primitive_actors_reject_empty_centers(factory):
    with pytest.raises(ValueError, match="at least one"):
        factory(np.zeros((0, 3)))
