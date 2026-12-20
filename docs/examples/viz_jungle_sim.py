"""
===================================================
Jungle Ecosystem: A Survival Simulation in FURY
===================================================

In this tutorial we build a living jungle. Lions hunt deer, elephants defend
the herd, and every animal gets thirsty, hungry, older and, when it is fed and
safe, finds a mate. We tune the world with FURY sliders while it runs and fly a
camera over it, or dive into the life of a single animal and back out to a
bird's-eye view.

Controls: drag to look around, ``WASD`` to fly, the arrow keys to turn,
``Q``/``E`` to rise and sink, the mouse wheel to zoom, a click on an animal (or a
species button) to follow it, and the *BIRD'S EYE* button to return to the
overview.

The animals are the elephant, lion and deer from Kenney's Cube Pets pack
(CC0, https://kenney.nl/assets). ``polyxios`` downloads them from the
``polyxios-data`` catalog on first use and reuses the cached copies after that.
"""

from collections import namedtuple
from itertools import count
import os
from time import perf_counter
from types import SimpleNamespace

import numpy as np
import polyxios as px

from fury import actor, ui, window
from fury.lib import AmbientLight, linalg
from fury.window import EventType

###############################################################################
# Step 1: Describe the species
# ----------------------------
# Everything that differs between the animals lives in one table. The
# simulation only ever looks a value up by species name, so adding an animal
# means adding a row here and a model to load below.

Species = namedtuple(
    "Species",
    "count limit scale health max_age speed run_speed hunger_rate thirst_rate "
    "cohesion alignment separation young",
)
SPECIES = {
    "lion": Species(
        12, 25, 3.0, 150.0, 90.0, 7.0, 15.5, 0.5, 1.0, 1.0, 0.8, 1.2, "Cub"
    ),
    "elephant": Species(
        10, 25, 5.5, 500.0, 140.0, 3.5, 8.5, 0.45, 0.55, 2.2, 0.2, 1.8, "Calf"
    ),
    "deer": Species(
        55, 100, 2.6, 100.0, 75.0, 10.0, 14.0, 0.9, 1.1, 1.8, 1.2, 1.5, "Fawn"
    ),
}

MAP_SIZE = 600.0
MAP_RADIUS = 290.0
LAKE_RADIUS = 55.0
VEGETATION_PATCHES = np.array(
    [
        [-150.0, 0.0, -150.0],
        [160.0, 0.0, 160.0],
        [-180.0, 0.0, 120.0],
        [180.0, 0.0, -150.0],
        [0.0, 0.0, -220.0],
    ]
)

MIN_SPEED = 2.0
NEED_START = {"food": 40.0, "water": 45.0}
NEED_MET = 10.0
NEED_URGENT = 85.0
STARVATION_DAMAGE = 1.5
MAX_POPULATION = 150
LION_FLEE_RANGE = 40.0
LION_HUNT_FLEE_RANGE = 15.0
LION_FINISH_RANGE = 15.0
DEER_FLEE_RANGE = 32.0
NURSING_RANGE = 15.0
ELEPHANT_CHARGE_RANGE = 12.0
ELEPHANT_DAMAGE = 12.0

# Simulated seconds per real second, and the largest step the animals may take
# at once. Bigger steps would let them jump past each other.
SIM_TIME_SCALE = 10.0
MAX_SIM_STEP = 0.17
MAX_SIM_STEPS_PER_FRAME = 12

###############################################################################
# Step 2: Load the animal models
# ------------------------------
# ``px.fetch`` returns the cached path of a Kenney model, downloading it and its
# ``colormap.png`` texture on first use. ``px.read`` splits the mesh along its
# texture seams so every vertex carries one texture coordinate, which is what
# ``actor.surface`` expects. OBJ texture coordinates start at the bottom of the
# image and textures at the top, so we flip them.
#
# One template mesh is built per species. Every animal of that species shares
# its geometry and material, so a hundred deer cost one texture upload.


def load_animal(species):
    """Build the template mesh of a species."""
    path = px.fetch(f"kenney-animal-{species}.obj")
    poly = px.read(path, split_seams=True)
    texcoords = poly.vertex_attrs["texcoords"].astype(np.float32)
    texcoords[:, 1] = 1.0 - texcoords[:, 1]
    template = actor.surface(
        poly.vertices,
        poly.faces,
        texture=os.path.join(os.path.splitext(path)[0], "colormap.png"),
        texture_coords=texcoords,
    )
    template.material.pick_write = True
    return template, poly.vertices[:, 1].max()


TEMPLATES = {species: load_animal(species) for species in SPECIES}

###############################################################################
# Step 3: Build the terrain
# -------------------------
# The ground is a height map of rolling hills that flattens into a lake in the
# middle. ``get_terrain_height`` is also how animals and the camera stay on top
# of the hills later on.


def get_terrain_height(x, z):
    """Compute terrain elevation at ``(x, z)``, flattened near the central lake."""
    hills = 12.0 * np.sin(x / 45.0) * np.cos(z / 45.0) + 6.0 * np.cos(x / 90.0)
    lake_distance = np.hypot(x, z)
    flatten = np.clip((lake_distance - LAKE_RADIUS) / 25.0, 0.0, 1.0)
    # The bank crosses the water level exactly at the shoreline
    bank = np.clip((lake_distance - LAKE_RADIUS) / 8.0, -1.0, 1.0) * 1.5
    return hills * flatten + bank


def generate_terrain(*, grid_size=120):
    """Build the terrain mesh vertices, triangle faces, and vertex colors."""
    n = grid_size + 1
    axis = np.linspace(-MAP_SIZE / 2, MAP_SIZE / 2, n)
    xs, zs = np.meshgrid(axis, axis, indexing="ij")
    ys = get_terrain_height(xs, zs)
    vertices = np.column_stack([xs.ravel(), ys.ravel(), zs.ravel()]).astype(np.float32)

    height = np.clip((ys.ravel() + 15.0) / 30.0, 0.0, 1.0)[:, None]
    grass = np.array([0.05, 0.20, 0.05]) + np.array([0.13, 0.14, 0.03]) * height
    shore = (
        1.0 - np.clip((np.hypot(xs, zs).ravel() - LAKE_RADIUS) / 10.0, 0, 1)[:, None]
    )
    rgb = grass * (1.0 - shore) + np.array([0.62, 0.52, 0.32]) * shore
    colors = np.column_stack([rgb, np.ones(len(rgb))]).astype(np.float32)

    row, col = np.meshgrid(np.arange(n - 1), np.arange(n - 1), indexing="ij")
    top_left = (row * n + col).ravel()
    bottom_left = ((row + 1) * n + col).ravel()
    top_right = (row * n + col + 1).ravel()
    bottom_right = ((row + 1) * n + col + 1).ravel()
    faces = np.concatenate(
        [
            np.column_stack([top_left, bottom_left, top_right]),
            np.column_stack([bottom_left, bottom_right, top_right]),
        ]
    ).astype(np.int32)
    return vertices, faces, colors


scene = window.Scene()
scene.background = (0.62, 0.82, 0.95)
scene.add(AmbientLight(color=(0.55, 0.6, 0.55), intensity=1.8))

vertices, faces, colors = generate_terrain()
ground = actor.surface(vertices, faces=faces, colors=colors)
lake = actor.cylinder(
    centers=np.array([[0.0, 0.02, 0.0]]),
    directions=np.array([[0.0, 1.0, 0.0]]),
    colors=(0.10, 0.45, 0.70),
    height=0.08,
    radii=LAKE_RADIUS,
    sectors=128,
)
scene.add(ground, lake)

###############################################################################
# Step 4: Plant the vegetation
# ----------------------------
# Five patches of bushes are the grazers' food. All their cones are one batched
# actor, so the scene draws them in a single call.

bush_xz = np.repeat(VEGETATION_PATCHES[:, [0, 2]], 12, axis=0)
bush_xz = bush_xz + np.random.uniform(-15.0, 15.0, bush_xz.shape)
bush_heights = np.random.uniform(4.0, 8.0, len(bush_xz))
bush_centers = np.column_stack(
    [
        bush_xz[:, 0],
        get_terrain_height(bush_xz[:, 0], bush_xz[:, 1]) + bush_heights * 0.4,
        bush_xz[:, 1],
    ]
)
scene.add(
    actor.cone(
        centers=bush_centers,
        directions=np.tile([0.0, 1.0, 0.0], (len(bush_centers), 1)),
        colors=(0.10, 0.42, 0.14),
        height=bush_heights,
        radii=bush_heights * 0.4,
    )
)

###############################################################################
# Step 5: Keep the simulation state in one place
# ----------------------------------------------
# The sliders we build later write into ``state["factors"]``, one row of
# multipliers for the whole jungle (``"global"``) and one per species. The
# simulation multiplies the two, so ``factor("hunger", "deer")`` is the global
# hunger slider times the deer hunger slider.

FACTORS = ("speed", "hunger", "thirst", "age", "mating", "hunting")

state = {
    "animals": [],
    "selected_animal": None,
    "factors": {scope: dict.fromkeys(FACTORS, 1.0) for scope in ("global", *SPECIES)},
    "rates": {"cohesion": 1.0, "separation": 1.0, "speed": 1.0},
    "clock": 0.0,
    "last_tick": None,
    "next_label_update": 0.0,
    "screen_size": None,
    "layout_due": [],
    "keys": set(),
    "drag_from": None,
    "yaw": 0.0,
    "pitch": 0.0,
    "cam_pos": np.zeros(3),
    "zoom": 0.0,
    "chase_distance": 25.0,
    "homing": False,
}
animal_ids = count()


def factor(name, species):
    """Return the slider multiplier that applies to a species."""
    return state["factors"]["global"][name] * state["factors"][species][name]


def unit(vector):
    """Scale a vector to unit length without dividing by zero."""
    return vector / (np.linalg.norm(vector) + 1e-5)


###############################################################################
# Step 6: Spawn the animals
# -------------------------
# Each animal is a plain dictionary next to its mesh. The mesh remembers the
# animal's id in ``animal_id``, which is how a click on the 3D view finds it.

selection_marker = actor.cone(
    centers=np.zeros((1, 3)),
    directions=np.array([[0.0, -1.0, 0.0]]),
    colors=(1.0, 0.8, 0.1),
    height=3.0,
    radii=1.4,
)
selection_marker.visible = False
scene.add(selection_marker)


def spawn_animal(species, position, *, is_child=False):
    """
    Add an animal to the scene and the simulation.

    Parameters
    ----------
    species : str
        Species name.
    position : ndarray
        Ground position.
    is_child : bool, optional
        Whether the animal is born young.
    """
    template, _ = TEMPLATES[species]
    mesh = actor.create_mesh(template.geometry, template.material)
    scale = SPECIES[species].scale * (0.4 if is_child else 1.0)
    mesh.local.scale = (scale, scale, scale)
    position[1] = get_terrain_height(position[0], position[2])
    mesh.local.position = position
    scene.add(mesh)

    velocity = np.random.randn(3).astype(np.float32)
    velocity[1] = 0.0
    velocity = unit(velocity) * SPECIES[species].speed
    animal = {
        "id": next(animal_ids),
        "species": species,
        "pos": np.array(position, dtype=np.float32),
        "vel": velocity,
        "heading": unit(velocity),
        "actor": mesh,
        "age": 0.0 if is_child else np.random.uniform(16.0, 45.0),
        "health": SPECIES[species].health,
        "hunger": np.random.uniform(10.0, 30.0),
        "thirst": np.random.uniform(10.0, 30.0),
        "is_child": is_child,
        "gender": np.random.choice(["M", "F"]),
        "cooldown": np.random.uniform(5.0, 15.0),
        "hunt_target_id": None,
        "goal": None,
    }
    mesh.animal_id = animal["id"]
    state["animals"].append(animal)
    return animal


for name, params in SPECIES.items():
    for _ in range(params.count):
        x, z = np.random.uniform(-250.0, 250.0, 2)
        spawn_animal(name, np.array([x, 0.0, z]))

###############################################################################
# Step 7: Give animals needs and goals
# ------------------------------------
# An animal works on one need at a time, food or water, and keeps at it until
# the need is met, so it does not turn around halfway between the lake and its
# food. It only switches early when the other need becomes urgent.


def choose_goal(animal):
    """Choose which need an animal works on."""
    level = {"food": animal["hunger"], "water": animal["thirst"]}
    goal = animal["goal"]
    if goal is not None:
        other = "water" if goal == "food" else "food"
        if level[other] >= NEED_URGENT and level[goal] < NEED_URGENT:
            return other
        if level[goal] > NEED_MET:
            return goal
    due = [need for need in level if level[need] > NEED_START[need]]
    return max(due, key=lambda need: level[need]) if due else None


def update_needs(animal, dt):
    """Age an animal and build up its hunger and thirst for one step."""
    species = animal["species"]
    params = SPECIES[species]
    animal["age"] += dt * 0.008 * factor("age", species)
    animal["hunger"] += dt * params.hunger_rate * factor("hunger", species)
    if np.hypot(animal["pos"][0], animal["pos"][2]) <= LAKE_RADIUS:
        animal["thirst"] = max(0.0, animal["thirst"] - dt * 15.0)
    else:
        animal["thirst"] += dt * params.thirst_rate * factor("thirst", species)
    animal["hunger"] = min(animal["hunger"], 100.0)
    animal["thirst"] = min(animal["thirst"], 100.0)
    animal["cooldown"] = max(0.0, animal["cooldown"] - dt)

    if animal["is_child"]:
        scale = params.scale * (0.4 + min(0.6, animal["age"] * 0.05))
        animal["actor"].local.scale = (scale, scale, scale)
        animal["is_child"] = animal["age"] <= 12.0

    if animal["hunger"] >= 100.0 or animal["thirst"] >= 100.0:
        animal["health"] -= dt * STARVATION_DAMAGE
    else:
        animal["health"] = min(params.health, animal["health"] + dt * 1.5)


###############################################################################
# Step 8: Let animals sense each other
# ------------------------------------
# Every step starts with one table of ground distances between all animals, so
# an animal never scans the whole herd on its own. ``nearest`` and
# ``flocking_force`` read that table.


def sense_world(animals):
    """Collect positions, velocities and pairwise distances of all animals."""
    positions = np.array([a["pos"] for a in animals], dtype=np.float64).reshape(-1, 3)
    positions[:, 1] = 0.0
    offsets = positions[:, None, :] - positions[None, :, :]
    return SimpleNamespace(
        animals=animals,
        positions=positions,
        velocities=np.array([a["vel"] for a in animals], dtype=np.float64).reshape(
            -1, 3
        ),
        offsets=offsets,
        distances=np.linalg.norm(offsets, axis=-1),
        species={
            name: np.array(
                [i for i, a in enumerate(animals) if a["species"] == name], dtype=int
            )
            for name in SPECIES
        },
        index_by_id={a["id"]: i for i, a in enumerate(animals)},
    )


def nearest(world, i, candidates):
    """
    Return the living candidate closest to an animal and its distance.

    Parameters
    ----------
    world : SimpleNamespace
        The result of ``sense_world``.
    i : int
        Index of the animal.
    candidates : ndarray
        Indices to search.
    """
    alive = candidates[[world.animals[j]["health"] > 0.0 for j in candidates]]
    if alive.size == 0:
        return None, np.inf
    best = alive[np.argmin(world.distances[i, alive])]
    return best, world.distances[i, best]


def flocking_force(world, i, mates, weight):
    """
    Steer an animal with its herd: stay close, align, and keep apart.

    Parameters
    ----------
    world : SimpleNamespace
        The result of ``sense_world``.
    i : int
        Index of the animal.
    mates : ndarray
        Indices of the others of its species.
    weight : float
        How much it cares about cohesion and alignment.
    """
    params = SPECIES[world.animals[i]["species"]]
    cohesion = alignment = separation = np.zeros(3)
    if mates.size > 0:
        squared = world.distances[i, mates] ** 2
        near = mates[squared < 60.0**2]
        if near.size > 0:
            cohesion = world.positions[near].mean(axis=0) - world.positions[i]
            alignment = world.velocities[near].mean(axis=0) - world.velocities[i]
        crowded = squared < 12.0**2
        if np.any(crowded):
            separation = np.sum(
                world.offsets[i, mates[crowded]] / (squared[crowded][:, None] + 1e-5),
                axis=0,
            )
    return (
        cohesion * params.cohesion * 0.1 * state["rates"]["cohesion"]
        + alignment * params.alignment * 0.1
    ) * weight + separation * params.separation * 0.3 * state["rates"]["separation"]


###############################################################################
# Step 9: Hunt, flee and defend
# -----------------------------
# Lions chase the nearest deer, or the one a packmate already hunts, and share
# the kill with the pride. Deer flee lions, lions keep away from elephants, and
# an adult elephant charges any lion that comes close.


def choose_prey(world, i, mates):
    """
    Pick the deer a lion hunts.

    Parameters
    ----------
    world : SimpleNamespace
        The result of ``sense_world``.
    i : int
        Index of the animal.
    mates : ndarray
        Indices of the others of its species.
    """
    lion = world.animals[i]

    def live_deer(animal_id):
        index = world.index_by_id.get(animal_id)
        if index is None:
            return None
        deer = world.animals[index]
        return index if deer["species"] == "deer" and deer["health"] > 0.0 else None

    own = live_deer(lion["hunt_target_id"])
    if own is not None and world.distances[i, own] < LION_FINISH_RANGE:
        return own
    if lion["goal"] != "food" or lion["is_child"]:
        return None
    for j in mates[world.distances[i, mates] < 40.0]:
        packmate_prey = live_deer(world.animals[j]["hunt_target_id"])
        if packmate_prey is not None:
            return packmate_prey
    return nearest(world, i, world.species["deer"])[0]


def attack(world, i, prey, mates, dt):
    """
    Let a lion bite its prey, eat, and share the kill when the prey dies.

    Parameters
    ----------
    world : SimpleNamespace
        The result of ``sense_world``.
    i : int
        Index of the animal.
    prey : int
        Index of the prey.
    mates : ndarray
        Indices of the others of its species.
    dt : float
        Simulated time of this step.
    """
    lion, deer = world.animals[i], world.animals[prey]
    damage = dt * 45.0 * factor("hunting", "lion")
    deer["health"] -= damage
    lion["hunger"] = max(0.0, lion["hunger"] - damage * 1.5)
    if deer["health"] <= 0.0:
        pride = mates[world.distances[i, mates] < LION_FINISH_RANGE]
        for member in (i, *pride):
            hunter = world.animals[member]
            if member == i or hunter["hunt_target_id"] == deer["id"]:
                hunter["hunger"] = 0.0
                hunter["hunt_target_id"] = None


def try_breeding(world, i, mates, births):
    """
    Let a fed, safe adult breed with a nearby partner of the other sex.

    Parameters
    ----------
    world : SimpleNamespace
        The result of ``sense_world``.
    i : int
        Index of the animal.
    mates : ndarray
        Indices of the others of its species.
    births : list
        Collects ``(species, position)`` of new babies.
    """
    animal = world.animals[i]
    species = animal["species"]
    in_species = world.species[species].size + sum(s == species for s, _ in births)
    if (
        animal["cooldown"] > 0.0
        or animal["is_child"]
        or len(world.animals) + len(births) >= MAX_POPULATION
        or in_species >= SPECIES[species].limit
    ):
        return
    for j in mates[world.distances[i, mates] < 12.0]:
        partner = world.animals[j]
        if (
            partner["gender"] != animal["gender"]
            and partner["health"] > 0.0
            and partner["cooldown"] <= 0.0
            and not partner["is_child"]
        ):
            cooldown = 35.0 / (factor("mating", species) + 1e-5)
            animal["cooldown"] = partner["cooldown"] = cooldown
            births.append((species, (world.positions[i] + world.positions[j]) * 0.5))
            return


###############################################################################
# Step 10: Step the ecosystem
# ---------------------------
# One step updates every animal's needs, removes the dead, and then lets each
# survivor add up its steering forces: herd, thirst, hunger, fear and the edge
# of the map. The animal then moves along the sum, never faster than its
# current speed limit.


def step_animal(world, i, dt, births):
    """
    Steer and move one animal for one step.

    Parameters
    ----------
    world : SimpleNamespace
        The result of ``sense_world``.
    i : int
        Index of the animal.
    dt : float
        Simulated time of this step.
    births : list
        Collects ``(species, position)`` of new babies.
    """
    animal = world.animals[i]
    species = animal["species"]
    params = SPECIES[species]
    position = world.positions[i]
    child = animal["is_child"]
    walk = params.speed * factor("speed", species) * (0.6 if child else 1.0)
    run = params.run_speed * factor("speed", species) * (0.6 if child else 1.0)

    animal["goal"] = choose_goal(animal)
    mates = world.species[species]
    mates = mates[mates != i]
    steer = flocking_force(world, i, mates, 0.1 if animal["goal"] else 1.0)

    if animal["goal"] == "water" and np.linalg.norm(position) > LAKE_RADIUS:
        steer -= unit(position) * 2.8

    if species != "lion" and animal["goal"] == "food":
        to_patches = VEGETATION_PATCHES - position
        patch_distance = np.linalg.norm(to_patches, axis=1)
        closest = np.argmin(patch_distance)
        steer += unit(to_patches[closest]) * 2.2
        if patch_distance[closest] < 25.0:
            animal["hunger"] = max(0.0, animal["hunger"] - dt * 15.0)

    if child:
        adults_near = [
            j
            for j in mates[world.distances[i, mates] < NURSING_RANGE]
            if not world.animals[j]["is_child"] and world.animals[j]["health"] > 0.0
        ]
        if adults_near:
            animal["hunger"] = max(0.0, animal["hunger"] - dt * 15.0)
        elif species == "lion" and animal["goal"] == "food":
            adults = mates[[not world.animals[j]["is_child"] for j in mates]]
            adult, _ = nearest(world, i, adults)
            if adult is not None:
                steer -= unit(world.offsets[i, adult]) * 2.2

    prey = choose_prey(world, i, mates) if species == "lion" else None
    animal["hunt_target_id"] = None if prey is None else world.animals[prey]["id"]
    if prey is not None:
        speed_limit = run
        steer -= unit(world.offsets[i, prey]) * 3.8
        if world.distances[i, prey] < 3.5:
            attack(world, i, prey, mates, dt)
    else:
        speed_limit = walk

    if species == "deer":
        lion, distance = nearest(world, i, world.species["lion"])
        if lion is not None and distance < DEER_FLEE_RANGE:
            speed_limit = run
            steer += unit(world.offsets[i, lion]) * 3.8

    if species == "lion":
        bold = prey is not None and animal["health"] > 0.6 * params.health
        reach = LION_HUNT_FLEE_RANGE if bold else LION_FLEE_RANGE
        elephants = world.species["elephant"]
        elephants = elephants[world.distances[i, elephants] < reach]
        if elephants.size > 0:
            speed_limit = run
            directions = world.offsets[i, elephants] / (
                world.distances[i, elephants][:, None] + 1e-5
            )
            steer += directions.sum(axis=0) * 3.8

    if species == "elephant" and not child:
        lions = world.species["lion"]
        lion, distance = nearest(
            world, i, lions[[not world.animals[j]["is_child"] for j in lions]]
        )
        if lion is not None and distance < ELEPHANT_CHARGE_RANGE:
            speed_limit = run
            steer -= unit(world.offsets[i, lion]) * 4.2
            if distance < 4.5:
                world.animals[lion]["health"] -= dt * ELEPHANT_DAMAGE

    idle = animal["goal"] is None and prey is None
    if idle:
        speed_limit *= 0.3
        try_breeding(world, i, mates, births)

    if np.linalg.norm(position) > MAP_RADIUS - 10.0:
        steer -= unit(position) * 3.5

    velocity = animal["vel"] + steer * dt * 22.0
    velocity[1] = 0.0
    speed = np.linalg.norm(velocity)
    if speed > speed_limit:
        velocity *= speed_limit / speed
    elif speed < MIN_SPEED:
        velocity *= MIN_SPEED / (speed + 1e-5)
    animal["vel"] = velocity.astype(np.float32)
    animal["pos"] += animal["vel"] * dt

    distance_from_center = np.hypot(animal["pos"][0], animal["pos"][2])
    if distance_from_center > MAP_RADIUS:
        animal["pos"][[0, 2]] *= MAP_RADIUS / distance_from_center
        inward = -animal["pos"] * np.array([1.0, 0.0, 1.0])
        animal["vel"] = (unit(inward) * np.linalg.norm(animal["vel"])).astype(
            np.float32
        )
    animal["pos"][1] = get_terrain_height(animal["pos"][0], animal["pos"][2])
    if np.linalg.norm(animal["vel"]) > 1e-3:
        animal["heading"] = unit(animal["vel"])


def step_ecosystem(dt):
    """Advance every animal by one fixed simulation step."""
    for animal in state["animals"]:
        if animal["health"] > 0.0:
            update_needs(animal, dt)

    living = []
    for animal in state["animals"]:
        if (
            animal["health"] <= 0.0
            or animal["age"] >= SPECIES[animal["species"]].max_age
        ):
            scene.remove(animal["actor"])
            if state["selected_animal"] == animal["id"]:
                state["selected_animal"] = None
        else:
            living.append(animal)
    state["animals"] = living

    world = sense_world(living)
    births = []
    for i, animal in enumerate(living):
        if animal["health"] > 0.0:
            step_animal(world, i, dt, births)
    for species, position in births:
        spawn_animal(species, position, is_child=True)


###############################################################################
# Step 11: Build the heads-up display
# -----------------------------------
# The info panel shows the population and the stats of the animal we follow,
# with one button per species and a button back to the bird's-eye view. The
# tuning panel is a ``TabUI`` with one tab for the whole jungle and one per
# species.
#
# Each slider row is a fixed name on the left and a slider on the right. The
# slider's own label is only its ``1.0x`` value, so when we drag the handle just
# that value follows it and the name stays put.

LABEL_COLOR = (0.85, 0.85, 0.85)
TITLE_COLOR = (0.95, 0.8, 0.2)
BUTTON_STATES = {
    "default": (0.15, 0.25, 0.15),
    "hover": (0.3, 0.4, 0.3),
    "pressed": (0.1, 0.2, 0.1),
}


def add_text(parent, text, position, *, tab=None, title=False):
    """
    Add a text label to a panel.

    Parameters
    ----------
    parent : Panel2D or TabUI
        Panel or tab container.
    text : str
        Label text.
    position : ndarray
        Where it goes.
    tab : int, optional
        Tab index in ``control_panel``.
    title : bool, optional
        Draw it as a gold section title.
    """
    label = ui.TextBlock2D(
        text=text,
        font_size=14 if title else 13,
        color=TITLE_COLOR if title else LABEL_COLOR,
        bold=title,
        dynamic_bbox=True,
    )
    if tab is None:
        parent.add_element(label, position)
    else:
        parent.add_element(tab, label, position)
    return label


def add_button(panel, text, position, size, on_click):
    """
    Add a text button to a panel.

    Parameters
    ----------
    panel : Panel2D
        Receiving panel.
    text : str
        Label text.
    position : ndarray
        Where it goes.
    size : (int, int)
        Width and height.
    on_click : callable
        Called with the click event.
    """
    button = ui.TextButton2D(text, size=size, font_size=13, states=BUTTON_STATES)
    button.child.color = (1.0, 1.0, 1.0)
    button.on_clicked = on_click
    panel.add_element(button, position)


def find_animal(animal_id):
    """Look up a living animal by id."""
    return next((a for a in state["animals"] if a["id"] == animal_id), None)


def select_closest_animal(species):
    """Follow the animal of ``species`` closest to the camera."""
    candidates = [a for a in state["animals"] if a["species"] == species]
    if candidates:
        closest = min(
            candidates, key=lambda a: np.linalg.norm(a["pos"] - state["cam_pos"])
        )
        state["selected_animal"] = closest["id"]
        state["homing"] = False


def go_to_birds_eye(event):
    """Stop following an animal and fly the camera back to the overview."""
    state["selected_animal"] = None
    state["homing"] = True


info_panel = ui.Panel2D(
    size=(320, 315), color=(0.06, 0.09, 0.06), has_border=True, border_width=2
)
add_text(info_panel, "JUNGLE ECOSYSTEM", (20, 15), title=True)
legend = add_text(info_panel, "", (20, 42))
for column, name in enumerate(SPECIES):
    add_button(
        info_panel,
        name.upper(),
        (20 + column * 95, 68),
        (85, 26),
        lambda event, name=name: select_closest_animal(name),
    )
add_button(info_panel, "BIRD'S EYE", (20, 102), (275, 26), go_to_birds_eye)
add_text(info_panel, "SELECTED ANIMAL STATUS", (20, 143), title=True)
stats_left = add_text(info_panel, "", (20, 167))
stats_right = add_text(info_panel, "", (165, 167))

control_panel = ui.TabUI(
    size=(340, 700),
    tab_titles=["Global", "Lion", "Elephant", "Deer"],
    startup_tab_id=0,
    font_size=16,
    active_color=(0.2, 0.5, 0.8, 1.0),
    inactive_color=(0.12, 0.18, 0.12, 1.0),
)
for tab in control_panel.tabs:
    tab.text_block.color = (1.0, 1.0, 1.0)
sliders = []


def add_slider(tab, y, name, values, key, *, low=0.0, high=3.0):
    """
    Add a labelled slider row that edits ``values[key]``.

    Parameters
    ----------
    tab : int
        Tab index in ``control_panel``.
    y : float
        Vertical position.
    name : str
        Fixed label.
    values : dict
        Dict that receives the value.
    key : str
        Key of ``values``.
    low : float, optional
        Smallest value.
    high : float, optional
        Largest value.
    """
    add_text(control_panel, name, (20, y + 2), tab=tab)
    slider = ui.LineSlider2D(
        initial_value=1.0,
        min_value=low,
        max_value=high,
        length=160,
        font_size=13,
        text_template="{value:.1f}x",
    )

    def on_change(slider):
        values[key] = slider.value

    slider.on_change = on_change
    control_panel.add_element(tab, slider, (125, y))
    sliders.append(slider)


def reset_factors(event):
    """Put every slider, and so every multiplier, back to one."""
    for slider in sliders:
        slider.value = 1.0


for tab, scope in enumerate(("global", *SPECIES)):
    add_text(
        control_panel, f"{scope.upper()} TUNING FACTORS", (20, 15), tab=tab, title=True
    )
    shown = [n for n in FACTORS if n != "hunting" or scope in ("global", "lion")]
    for row, name in enumerate(shown):
        add_slider(
            tab, 75 + row * 50, f"{name.title()} Factor", state["factors"][scope], name
        )

add_text(control_panel, "SIMULATION RATE CONTROLS", (20, 385), tab=0, title=True)
for row, (key, label, high) in enumerate(
    (
        ("cohesion", "Cohesion", 3.0),
        ("separation", "Separation", 3.0),
        ("speed", "Sim Speed", 10.0),
    )
):
    add_slider(
        0,
        435 + row * 50,
        label,
        state["rates"],
        key,
        low=1.0 if key == "speed" else 0.0,
        high=high,
    )
reset_button = ui.TextButton2D(
    "RESET ALL FACTORS", size=(250, 26), font_size=13, states=BUTTON_STATES
)
reset_button.child.color = (1.0, 1.0, 1.0)
reset_button.on_clicked = reset_factors
control_panel.add_element(0, reset_button, (20, 590))

scene.add(info_panel, control_panel)

###############################################################################
# Step 12: Move the camera
# ------------------------
# The camera has three modes, and each frame runs exactly one of them:
#
# * *chase*: an animal is selected and the camera glides to a spot behind it;
# * *homing*: the *BIRD'S EYE* button was pressed and the camera glides back to
#   the overview;
# * *free flight*: the user flies the camera with the keys, the mouse and the
#   wheel.
#
# The camera keeps its own yaw and pitch, so we switch FURY's camera controller
# off. Whatever the mode, the camera is finally clamped above the ground and
# inside the map, so no input can send it somewhere the view is lost.

HOME_POSITION = np.array([0.0, 170.0, 240.0])
HOME_TARGET = np.array([0.0, 0.0, 30.0])
PITCH_LIMIT = np.pi / 2.2
CAMERA_LIMIT = 350.0
CAMERA_CEILING = 400.0
FLY_SPEED = 150.0
LOOK_KEY_SPEED = 1.5
ZOOM_PER_WHEEL_UNIT = 0.25
FLY_KEYS = {"w": (0, 0, -1), "s": (0, 0, 1), "a": (-1, 0, 0), "d": (1, 0, 0)}
LIFT_KEYS = {"q": 1.0, "e": -1.0}
LOOK_KEYS = {
    "arrowleft": (1, 0),
    "arrowright": (-1, 0),
    "arrowup": (0, 1),
    "arrowdown": (0, -1),
}


def look_rotation():
    """Return the camera rotation for the current yaw and pitch."""
    yaw = linalg.quat_from_axis_angle((0, 1, 0), state["yaw"])
    pitch = linalg.quat_from_axis_angle((1, 0, 0), state["pitch"])
    return linalg.quat_mul(yaw, pitch)


def read_look_angles(camera):
    """Store the yaw and pitch the camera currently looks with."""
    forward = linalg.vec_transform_quat((0.0, 0.0, -1.0), camera.local.rotation)
    state["yaw"] = np.arctan2(-forward[0], -forward[2])
    state["pitch"] = np.arcsin(np.clip(forward[1], -0.99, 0.99))


def glide_camera(camera, position, target, real_dt):
    """
    Move the camera part of the way to a position while it looks at a target.

    Parameters
    ----------
    camera : Camera
        The camera.
    position : ndarray
        Where it goes.
    target : ndarray
        The point to look at.
    real_dt : float
        Real time since the last frame in seconds.
    """
    follow = 1.0 - np.exp(-6.0 * real_dt)
    camera.local.position = (
        camera.local.position + (position - camera.local.position) * follow
    )
    camera.look_at(target)
    read_look_angles(camera)


def fly_camera(camera, real_dt):
    """Turn and move the camera from the keys and the wheel."""
    turn = LOOK_KEY_SPEED * real_dt
    move, lift = np.zeros(3), 0.0
    for key in state["keys"]:
        dyaw, dpitch = LOOK_KEYS.get(key, (0, 0))
        state["yaw"] += turn * dyaw
        state["pitch"] = np.clip(
            state["pitch"] + turn * dpitch, -PITCH_LIMIT, PITCH_LIMIT
        )
        move += FLY_KEYS.get(key, (0, 0, 0))
        lift += LIFT_KEYS.get(key, 0.0)
    camera.local.rotation = look_rotation()

    direction = np.array([0.0, lift, 0.0])
    if np.any(move):
        direction += linalg.vec_transform_quat(unit(move), camera.local.rotation)
    if np.any(direction):
        direction = unit(direction)
    camera.local.position = camera.local.position + direction * FLY_SPEED * real_dt
    forward = linalg.vec_transform_quat((0.0, 0.0, -1.0), camera.local.rotation)
    camera.local.position = camera.local.position + forward * state["zoom"]


def update_camera(camera, selected, real_dt):
    """
    Run the camera mode that applies this frame, then keep the camera in bounds.

    Parameters
    ----------
    camera : Camera
        The camera.
    selected : dict or None
        The followed animal, or None.
    real_dt : float
        Real time since the last frame in seconds.
    """
    distance = state["chase_distance"]
    if selected is not None:
        heading = selected["heading"]
        position = (
            selected["pos"] - heading * distance + np.array([0.0, distance / 2, 0.0])
        )
        glide_camera(camera, position, selected["pos"] + heading * 4.0, real_dt)
    elif state["homing"]:
        glide_camera(camera, HOME_POSITION, HOME_TARGET, real_dt)
        state["homing"] = np.linalg.norm(camera.local.position - HOME_POSITION) > 1.0
    else:
        fly_camera(camera, real_dt)
    state["zoom"] = 0.0

    x, y, z = camera.local.position
    x, z = np.clip([x, z], -CAMERA_LIMIT, CAMERA_LIMIT)
    y = np.clip(y, get_terrain_height(x, z) + 5.0, CAMERA_CEILING)
    camera.local.position = np.array([x, y, z])
    state["cam_pos"] = np.array(camera.local.position)


###############################################################################
# Step 13: Read the mouse and keyboard
# ------------------------------------
# These handlers only record what the user did. ``update_camera`` applies it on
# the next frame. A press on an animal selects it, a press on the ground starts
# a look-around drag and unselects, and a press on the HUD does neither, so
# dragging a slider never swings the camera. The wheel adds to ``state["zoom"]``
# when flying and changes how far behind the animal the camera sits when chasing.


def is_ui_target(target):
    """Return whether an event target belongs to the 2D UI overlay."""
    while target is not None:
        if target is scene.ui_scene:
            return True
        target = getattr(target, "parent", None)
    return False


def on_pointer_down(event):
    """Select the pressed animal, or start looking around when pressing the world."""
    if hasattr(event.target, "animal_id"):
        state["selected_animal"] = event.target.animal_id
        state["homing"] = False
    elif event.button == 1 and not is_ui_target(event.target):
        state["selected_animal"] = None
        state["drag_from"] = (event.x, event.y)


def on_pointer_move(event):
    """Turn the camera while the pointer is dragged over the world."""
    if state["drag_from"] is None:
        return
    dx, dy = event.x - state["drag_from"][0], event.y - state["drag_from"][1]
    state["drag_from"] = (event.x, event.y)
    state["homing"] = False
    state["yaw"] -= dx * 0.003
    state["pitch"] = np.clip(state["pitch"] - dy * 0.003, -PITCH_LIMIT, PITCH_LIMIT)


def on_pointer_up(event):
    """Stop looking around."""
    state["drag_from"] = None


def on_wheel(event):
    """Zoom: move the flying camera forward, or the chase camera closer."""
    if is_ui_target(event.target):
        return
    amount = -np.clip(event.dy, -300.0, 300.0) * ZOOM_PER_WHEEL_UNIT
    state["homing"] = False
    if state["selected_animal"] is None:
        state["zoom"] += amount
    else:
        state["chase_distance"] = np.clip(
            state["chase_distance"] - amount / 3, 8.0, 80.0
        )


def on_key_down(event):
    """Record a pressed key for free-flight movement."""
    key = event.key.lower()
    state["keys"].add(key)
    if key in FLY_KEYS or key in LIFT_KEYS or key in LOOK_KEYS:
        state["homing"] = False


def on_key_up(event):
    """Forget a released key."""
    state["keys"].discard(event.key.lower())


def bind_input(renderer):
    """Connect the handlers above to a renderer."""
    for handler, event_type in (
        (on_pointer_down, EventType.POINTER_DOWN),
        (on_pointer_move, EventType.POINTER_MOVE),
        (on_pointer_up, EventType.POINTER_UP),
        (on_wheel, EventType.WHEEL),
        (on_key_down, EventType.KEY_DOWN),
        (on_key_up, EventType.KEY_UP),
    ):
        renderer.add_event_handler(handler, event_type)


###############################################################################
# Step 14: Run the loop
# ---------------------
# Every frame ``advance_simulation`` steps the ecosystem in small slices,
# moves the meshes to where the animals now are, refreshes the labels a few
# times a second, and then moves the camera. Laying out text is slow, so the
# HUD is only laid out after a resize.


def layout_hud(now, screen_size):
    """Place the two panels, repeating shortly after a resize."""
    if screen_size != state["screen_size"]:
        state["screen_size"] = screen_size
        state["layout_due"] = [now, now + 0.3, now + 1.0]
    if state["layout_due"] and now >= state["layout_due"][0]:
        state["layout_due"].pop(0)
        info_panel.set_position((15, 15))
        control_panel.set_position((screen_size[0] - 340.0, 15.0))


def update_labels(selected, populations):
    """Refresh the population legend and the stats of the selected animal."""
    legend.message = " | ".join(f"{n.title()}: {c}" for n, c in populations.items())
    if selected is None:
        stats_left.message = "Click an animal\nto monitor."
        stats_right.message = ""
        return
    kind = SPECIES[selected["species"]].young if selected["is_child"] else "Adult"
    stats_left.message = (
        f"Species: {selected['species'].upper()}\n"
        f"Class: {kind}\n"
        f"Sex: {'Male' if selected['gender'] == 'M' else 'Female'}\n"
        f"Health: {selected['health']:.1f}"
    )
    stats_right.message = (
        f"Hunger: {selected['hunger']:.1f}%\n"
        f"Thirst: {selected['thirst']:.1f}%\n"
        f"Age: {selected['age']:.1f}\n"
        f"CD: {selected['cooldown']:.1f}s"
    )


def advance_simulation(camera, screen_size, real_dt):
    """
    Advance the ecosystem, the HUD and the camera by one frame.

    Parameters
    ----------
    camera : Camera
        The camera.
    screen_size : tuple of float
        Logical window size.
    real_dt : float
        Real time since the last frame in seconds.
    """
    state["clock"] += real_dt
    now = state["clock"]
    # FURY reframes the camera on resize, so put it back where we left it
    camera.local.position = state["cam_pos"]
    layout_hud(now, screen_size)

    sim_time = real_dt * SIM_TIME_SCALE * state["rates"]["speed"]
    steps = min(
        max(1, int(np.ceil(sim_time / MAX_SIM_STEP - 1e-9))), MAX_SIM_STEPS_PER_FRAME
    )
    for _ in range(steps):
        step_ecosystem(min(sim_time / steps, MAX_SIM_STEP))

    for animal in state["animals"]:
        animal["actor"].local.position = animal["pos"]
        angle = np.arctan2(animal["heading"][0], animal["heading"][2])
        animal["actor"].local.rotation = linalg.quat_from_axis_angle((0, 1, 0), angle)

    selected = find_animal(state["selected_animal"])
    selection_marker.visible = selected is not None
    if selected is not None:
        height = TEMPLATES[selected["species"]][1] * selected["actor"].local.scale[1]
        selection_marker.local.position = selected["pos"] + np.array(
            [0.0, height + 3.0, 0.0]
        )
    if now >= state["next_label_update"]:
        state["next_label_update"] = now + 0.2
        populations = dict.fromkeys(SPECIES, 0)
        for animal in state["animals"]:
            populations[animal["species"]] += 1
        update_labels(selected, populations)
    update_camera(camera, selected, real_dt)


def sim_tick(show_manager):
    """Advance the simulation by the real time since the previous tick."""
    # FURY switches the controller back on whenever a click ends, so keep it off
    show_manager.screens[0].controller.enabled = False
    now = perf_counter()
    last_tick = state["last_tick"]
    real_dt = 1.0 / 60.0 if last_tick is None else min(now - last_tick, 0.1)
    state["last_tick"] = now
    advance_simulation(
        show_manager.screens[0].camera,
        tuple(show_manager.renderer.logical_size),
        real_dt,
    )
    show_manager.render()


def place_initial_camera(camera):
    """Put the camera in the bird's-eye position over the map."""
    camera.local.position = HOME_POSITION
    camera.look_at(HOME_TARGET)
    read_look_angles(camera)
    state["cam_pos"] = HOME_POSITION.copy()


def draw_on_top(world_object):
    """Draw a UI subtree over the 3D scene by disabling its depth test."""
    material = getattr(world_object, "material", None)
    if material is not None:
        material.depth_test = False
    for child in world_object.children:
        draw_on_top(child)


if __name__ == "__main__":
    show_manager = window.ShowManager(
        scene=scene, size=(1024, 768), title="Jungle Ecosystem Survival Simulator"
    )
    bind_input(show_manager.renderer)
    place_initial_camera(show_manager.screens[0].camera)
    draw_on_top(scene.ui_scene)
    show_manager.register_callback(sim_tick, 0.016, True, "JungleLoop", show_manager)
    show_manager.start()
