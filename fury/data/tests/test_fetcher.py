import asyncio
from contextlib import contextmanager
import functools
import gzip
import hashlib
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from os.path import join as pjoin
import tarfile
import threading
from urllib.parse import quote
import zipfile

import numpy as np
import numpy.testing as npt
import pytest

from fury.data import (
    fetch_gltf,
    fetch_viz_lucide_icons,
    list_gltf_sample_models,
    read_viz_gltf,
    read_viz_icons,
)
from fury.data.fetcher import _download_gltf_files, _make_fetcher, fetch_data
from fury.io import load_image

if "FURY_HOME" in os.environ:
    fury_home = os.environ["FURY_HOME"]
else:
    fury_home = pjoin(os.path.expanduser("~"), ".fury")

GLTF_DATA_URL = (
    "https://api.github.com/repos/KhronosGroup/glTF-Sample-Models/contents/2.0/"  # noqa
)


def tests_fetch_gltf():
    folder = pjoin(fury_home, "glTF")
    boxtex = pjoin(folder, "BoxTextured")
    boxtex = pjoin(boxtex, "glTF")
    models_list = ["BoxTextured", "Box"]
    if os.path.exists(boxtex):
        for path in os.listdir(boxtex):
            os.remove(pjoin(boxtex, path))
        os.rmdir(boxtex)

    fetch_gltf(name=models_list)
    list_gltf = os.listdir(folder)
    results = [model in list_gltf for model in models_list]

    npt.assert_equal(results, [True, True])
    npt.assert_raises(ValueError, fetch_gltf, name=["duck"])
    npt.assert_raises(ValueError, fetch_gltf, name=["Duck"], mode="GLTF")

    fetch_gltf()
    list_gltf = os.listdir(folder)
    default_list = ["BoxTextured", "Duck", "CesiumMilkTruck", "CesiumMan"]
    results = [model in list_gltf for model in default_list]
    npt.assert_equal(results, [True, True, True, True])

    items = os.listdir(boxtex)
    npt.assert_array_equal(len(items), 3)

    filenames, path = fetch_gltf(name="Box", mode="glTF-Binary")
    npt.assert_equal(len(filenames), 1)
    npt.assert_equal(os.listdir(path), filenames)

    gltf = pjoin(boxtex, "BoxTextured.gltf")
    with open(gltf) as f:
        gltf = json.loads(f.read())
    validate_gltf = gltf.get("asset")
    npt.assert_equal(validate_gltf["version"], str(2.0))


def test_list_gltf_sample_models():
    fetch_names = list_gltf_sample_models()
    default_list = ["BoxTextured", "Duck", "CesiumMilkTruck", "CesiumMan"]
    result = [model in fetch_names for model in default_list]
    npt.assert_equal(result, [True, True, True, True])


def test_read_viz_gltf():
    gltf_dir = pjoin(fury_home, "glTF")
    filenames, path = fetch_gltf(name="Box", mode="glTF-Binary")
    filename = read_viz_gltf("Box", mode="glTF-Binary")
    npt.assert_equal(filename, pjoin(path, filenames[0]))

    npt.assert_raises(ValueError, read_viz_gltf, "FURY", mode="glTF")

    box_gltf = pjoin(gltf_dir, "Box")
    for path in os.listdir(box_gltf):
        mode = pjoin(box_gltf, path)
        for file in os.listdir(mode):
            os.remove(pjoin(mode, file))
        os.rmdir(mode)
    npt.assert_raises(ValueError, read_viz_gltf, "Box")

    filenames, path = fetch_gltf(name="Box")
    out_path = read_viz_gltf("Box").split(os.sep)
    mode = out_path[-2:][0]
    npt.assert_equal(mode, "glTF")


def test_fetch_viz_lucide_icons():
    _, folder = fetch_viz_lucide_icons()
    pack = pjoin(folder, "lucide")

    with open(pjoin(pack, "manifest.json")) as f:
        manifest = json.load(f)
    npt.assert_equal(manifest["name"], "lucide")
    npt.assert_(len(manifest["icons"]) > 0)
    npt.assert_(os.path.isfile(pjoin(pack, "LICENSE")))
    for icon in manifest["icons"]:
        for relpath in (
            f"{icon}.png",
            f"{icon}-pressed.png",
            f"{icon}-filled.png",
            f"svg/{icon}.svg",
        ):
            npt.assert_(os.path.isfile(pjoin(pack, relpath)), relpath)

    npt.assert_equal(
        read_viz_icons(style="lucide", fname="play.png"), pjoin(pack, "play.png")
    )
    npt.assert_equal(read_viz_icons(fname="play.png"), pjoin(pack, "play.png"))
    npt.assert_equal(read_viz_icons(), pjoin(pack, "infinity.png"))
    npt.assert_(os.path.isfile(read_viz_icons()))

    idle = load_image(pjoin(pack, "play.png"))
    pressed = load_image(pjoin(pack, "play-pressed.png"))
    npt.assert_equal(idle.shape, (64, 64, 4))
    npt.assert_equal(pressed.shape, (64, 64, 4))
    npt.assert_array_equal(idle[..., 3], pressed[..., 3])
    painted = idle[..., 3] > 0
    npt.assert_(painted.any())
    npt.assert_(np.all(idle[painted, :3] == (68, 68, 68)))
    npt.assert_(np.all(pressed[painted, :3] == (187, 187, 187)))

    filled = load_image(pjoin(pack, "heart-filled.png"))
    outline = load_image(pjoin(pack, "heart.png"))
    npt.assert_equal(filled.shape, (64, 64, 4))
    npt.assert_(np.all(filled[filled[..., 3] > 0, :3] == (68, 68, 68)))
    npt.assert_(np.count_nonzero(filled[..., 3]) > np.count_nonzero(outline[..., 3]))


def test_read_viz_icons_rejects_a_missing_lucide_icon():
    with pytest.raises(FileNotFoundError, match=r"lucide\.dev/icons"):
        read_viz_icons(fname="play3.png")


@contextmanager
def serve_directory(directory):
    handler = functools.partial(SimpleHTTPRequestHandler, directory=str(directory))
    server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_address[1]}/"
    finally:
        server.shutdown()
        server.server_close()
        thread.join()


def sha_of(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_fetch_data_without_sha_keeps_an_existing_file(tmp_path):
    source = tmp_path / "source"
    source.mkdir()
    (source / "a.txt").write_text("first")
    dest = tmp_path / "dest"
    files = {"a.txt": ((source / "a.txt").as_uri(), None)}

    fetch_data(files, str(dest))
    (source / "a.txt").write_text("second")
    fetch_data(files, str(dest))

    assert (dest / "a.txt").read_text() == "first"


def test_fetcher_unzips_a_zip_archive(tmp_path):
    served = tmp_path / "served"
    served.mkdir()
    with zipfile.ZipFile(served / "ok.zip", "w") as archive:
        archive.writestr("inner/data.txt", "zipped")
    dest = tmp_path / "dest"

    with serve_directory(served) as url:
        fetcher = _make_fetcher(
            "fetch_zip",
            str(dest),
            url,
            ["ok.zip"],
            ["ok.zip"],
            sha_list=[sha_of(served / "ok.zip")],
            unzip=True,
        )
        fetcher()

    assert (dest / "inner" / "data.txt").read_text() == "zipped"


def test_fetcher_unzips_a_plain_gz_file(tmp_path):
    served = tmp_path / "served"
    served.mkdir()
    with gzip.open(served / "data.txt.gz", "wb") as archive:
        archive.write(b"gzipped")
    dest = tmp_path / "dest"

    with serve_directory(served) as url:
        fetcher = _make_fetcher(
            "fetch_gz",
            str(dest),
            url,
            ["data.txt.gz"],
            ["data.txt.gz"],
            sha_list=[sha_of(served / "data.txt.gz")],
            unzip=True,
        )
        fetcher()

    assert (dest / "data.txt").read_bytes() == b"gzipped"


def test_fetcher_unzips_a_tar_gz_archive(tmp_path):
    served = tmp_path / "served"
    served.mkdir()
    member = tmp_path / "member.txt"
    member.write_text("tarred")
    with tarfile.open(served / "ok.tar.gz", "w:gz") as archive:
        archive.add(member, arcname="member.txt")
    dest = tmp_path / "dest"

    with serve_directory(served) as url:
        fetcher = _make_fetcher(
            "fetch_tar",
            str(dest),
            url,
            ["ok.tar.gz"],
            ["ok.tar.gz"],
            sha_list=[sha_of(served / "ok.tar.gz")],
            unzip=True,
        )
        fetcher()

    assert (dest / "member.txt").read_text() == "tarred"


def test_fetcher_rejects_unknown_archive_extensions(tmp_path):
    served = tmp_path / "served"
    served.mkdir()
    (served / "data.rar").write_bytes(b"not an archive")
    dest = tmp_path / "dest"

    with serve_directory(served) as url:
        fetcher = _make_fetcher(
            "fetch_rar", str(dest), url, ["data.rar"], ["data.rar"], unzip=True
        )
        with pytest.raises(ValueError, match="not recognized"):
            fetcher()


def test_gltf_files_with_spaces_are_saved_under_their_decoded_names(tmp_path):
    served = tmp_path / "served"
    served.mkdir()
    names = ["Box With Spaces.bin", "Box With Spaces.gltf", "Normal Map.png"]
    for name in names:
        (served / name).write_bytes(b"payload " + name.encode())

    async def download():
        with serve_directory(served) as url:
            entries = [
                {
                    "download_url": url + quote(name),
                    "size": len(b"payload " + name.encode()),
                }
                for name in names
            ]
            return await _download_gltf_files(entries, str(tmp_path / "model"))

    f_names, folder = asyncio.run(download())

    assert f_names == names
    assert sorted(os.listdir(folder)) == sorted(names)
    for name in names:
        assert (tmp_path / "model" / name).read_bytes() == b"payload " + name.encode()


def test_zip_members_cannot_escape_the_destination(tmp_path):
    served = tmp_path / "served"
    served.mkdir()
    with zipfile.ZipFile(served / "evil.zip", "w") as archive:
        archive.writestr("../escaped.txt", "outside")
        archive.writestr("safe.txt", "inside")
    dest = tmp_path / "dest"

    with serve_directory(served) as url:
        fetcher = _make_fetcher(
            "fetch_evil",
            str(dest),
            url,
            ["evil.zip"],
            ["evil.zip"],
            sha_list=[sha_of(served / "evil.zip")],
            unzip=True,
        )
        fetcher()

    assert (dest / "safe.txt").read_text() == "inside"
    assert not (tmp_path / "escaped.txt").exists()
