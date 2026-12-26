"""Core operations: values, shapes, boundaries and error cases."""
import numpy as np
import pytest

import anspectra as ans


def rgb(h=64, w=64):
    img = np.zeros((h, w, 3), dtype=np.uint8)
    img[h // 4:3 * h // 4, w // 4:3 * w // 4] = [255, 0, 0]
    return img


def gray(h=64, w=64):
    return np.tile(np.arange(w, dtype=np.uint8), (h, 1))


# --- as_array validation -------------------------------------------------

@pytest.mark.parametrize("bad,exc", [
    (None, TypeError),
    ("photo.jpg", TypeError),
    (b"bytes", TypeError),
    (np.zeros((0, 0), np.uint8), ValueError),
    (np.zeros((0, 5), np.uint8), ValueError),
    (np.zeros((5, 0), np.uint8), ValueError),
    (np.zeros((5,), np.uint8), ValueError),
    (np.zeros((2, 2, 2, 2), np.uint8), ValueError),
    (np.zeros((4, 4, 2), np.uint8), ValueError),
    (np.zeros((4, 4, 5), np.uint8), ValueError),
    (np.array([[np.nan]]), ValueError),
    (np.array([[np.inf]]), ValueError),
    (np.array([[-np.inf]]), ValueError),
    (np.array([["a", "b"]]), TypeError),
    (np.array([[True, False]]), TypeError),
    ([[1, 2], [3]], ValueError),
])
def test_as_array_rejects_bad_input(bad, exc):
    with pytest.raises(exc):
        ans.as_array(bad)


def test_as_array_converts_and_clips():
    out = ans.as_array([[-10, 0, 128, 300]])
    assert out.dtype == np.uint8
    assert out.tolist() == [[0, 0, 128, 255]]
    out = ans.as_array(np.array([[10.9, 20.1]], dtype=np.float32))
    assert out.tolist() == [[10, 20]]
    out = ans.as_array(np.array([[1000]], dtype=np.int32))
    assert out.tolist() == [[255]]


def test_tiny_and_odd_sizes():
    for shape in [(1, 1), (1, 7), (7, 1), (3, 5), (63, 65)]:
        img = np.full(shape, 100, np.uint8)
        assert ans.grayscale(img).shape == shape
        assert ans.edges(img).shape == shape
        assert ans.blur(img).shape == shape
        assert ans.invert(img)[0, 0] == 155
    rgba = np.zeros((5, 7, 4), np.uint8)
    rgba[..., 3] = 128
    assert ans.grayscale(rgba).shape == (5, 7)
    assert ans.blur(rgba).shape == (5, 7, 4)
    one = np.full((5, 7, 1), 77, np.uint8)
    assert ans.grayscale(one).shape == (5, 7)
    assert ans.grayscale(one)[0, 0] == 77


# --- point ops ------------------------------------------------------------

def test_grayscale_values():
    img = np.array([[[255, 0, 0], [0, 255, 0], [0, 0, 255], [255, 255, 255]]],
                   dtype=np.uint8)
    out = ans.grayscale(img)
    assert out[0].tolist() == [76, 149, 29, 255]
    g = gray()
    assert np.array_equal(ans.grayscale(g), g)
    assert ans.grayscale(g) is not g


def test_invert_brightness_contrast():
    img = np.array([[0, 100, 255]], dtype=np.uint8)
    assert ans.invert(img).tolist() == [[255, 155, 0]]
    assert ans.brightness(img, 20).tolist() == [[20, 120, 255]]
    assert ans.brightness(img, -50).tolist() == [[0, 50, 205]]
    assert ans.contrast(img, 1.0).tolist() == [[0, 100, 255]]
    assert np.all(ans.contrast(img, 0.0) == 127)
    with pytest.raises(ValueError):
        ans.contrast(img, -1)
    with pytest.raises(ValueError):
        ans.brightness(img, np.nan)
    with pytest.raises(TypeError):
        ans.brightness(img, "bright")


def test_threshold_fixed_and_otsu():
    img = np.array([[0, 50, 150, 255]], dtype=np.uint8)
    assert ans.threshold(img, 100).tolist() == [[0, 0, 255, 255]]
    assert ans.threshold(img, 255).tolist() == [[0, 0, 0, 0]]
    assert ans.threshold(img, 0).tolist() == [[0, 255, 255, 255]]
    bimodal = np.zeros((20, 20), np.uint8)
    bimodal[:, 10:] = 200
    out = ans.threshold(bimodal)  # Otsu
    assert set(np.unique(out)) == {0, 255}
    assert np.all(out[:, :10] == 0) and np.all(out[:, 10:] == 255)
    uniform = np.full((8, 8), 90, np.uint8)
    assert set(np.unique(ans.threshold(uniform))).issubset({0, 255})
    assert ans.threshold(rgb()).shape == (64, 64)
    for bad in (-1, 256):
        with pytest.raises(ValueError):
            ans.threshold(img, bad)
    with pytest.raises(TypeError):
        ans.threshold(img, 1.5)


# --- geometric ops --------------------------------------------------------

def test_resize_shapes_and_methods():
    img = rgb()
    assert ans.resize(img, 32, 16).shape == (16, 32, 3)
    assert ans.resize(img, 32, 16, "nearest").shape == (16, 32, 3)
    assert ans.resize(gray(), 10, 10).shape == (10, 10)
    assert ans.resize(img, 1, 1).shape == (1, 1, 3)
    assert ans.resize(np.full((4, 4), 200, np.uint8), 8, 8)[0, 0] == 200
    same = ans.resize(gray(8, 8), 8, 8)
    assert np.array_equal(same, gray(8, 8))
    for w, h in [(0, 10), (10, 0), (-5, 10)]:
        with pytest.raises(ValueError):
            ans.resize(img, w, h)
    with pytest.raises(TypeError):
        ans.resize(img, 10.5, 10)
    with pytest.raises(ValueError):
        ans.resize(img, 10, 10, "cubic")


def test_crop_boundaries():
    img = rgb()
    assert ans.crop(img, 8, 8, 20, 10).shape == (10, 20, 3)
    assert ans.crop(img, 0, 0, 64, 64).shape == (64, 64, 3)
    assert ans.crop(img, -10, -10, 20, 20).shape == (10, 10, 3)  # clipped
    assert ans.crop(img, 60, 60, 20, 20).shape == (4, 4, 3)      # clipped
    with pytest.raises(ValueError):
        ans.crop(img, 100, 100, 10, 10)
    with pytest.raises(ValueError):
        ans.crop(img, 0, 0, 0, 10)
    with pytest.raises(TypeError):
        ans.crop(img, 0.5, 0, 10, 10)


def test_flip():
    img = np.array([[1, 2], [3, 4]], dtype=np.uint8)
    assert ans.flip(img).tolist() == [[2, 1], [4, 3]]
    assert ans.flip(img, "vertical").tolist() == [[3, 4], [1, 2]]
    assert np.array_equal(ans.flip(ans.flip(rgb())), rgb())
    with pytest.raises(ValueError):
        ans.flip(img, "diagonal")


# --- filters --------------------------------------------------------------

def test_blur_sharpen_edges():
    img = np.zeros((16, 16), np.uint8)
    img[8, 8] = 255
    blurred = ans.blur(img, 1)
    assert blurred.shape == (16, 16)
    assert blurred[8, 8] < 255 and blurred[8, 9] > 0
    assert np.all(ans.blur(np.full((8, 8), 50, np.uint8)) == 50)
    assert ans.blur(rgb(), 2).shape == (64, 64, 3)
    assert np.array_equal(ans.sharpen(img, 0), img)
    assert ans.sharpen(rgb()).shape == (64, 64, 3)
    edge_map = ans.edges(rgb())
    assert edge_map.shape == (64, 64)
    assert edge_map.max() > 0
    assert np.all(ans.edges(np.full((16, 16), 80, np.uint8)) == 0)
    for bad in (0, -1, 10000):
        with pytest.raises(ValueError):
            ans.blur(img, bad)
    with pytest.raises(TypeError):
        ans.blur(img, 1.5)
    with pytest.raises(ValueError):
        ans.sharpen(img, -0.5)


# --- pipeline -------------------------------------------------------------

def test_pipeline():
    pipe = ans.Pipeline().add(ans.grayscale).add(ans.edges)
    assert len(pipe) == 2
    assert "grayscale" in repr(pipe)
    assert pipe(rgb()).shape == (64, 64)
    assert ans.Pipeline([ans.grayscale])(rgb()).shape == (64, 64)
    assert ans.Pipeline()(rgb()).shape == (64, 64, 3)
    with pytest.raises(TypeError):
        ans.Pipeline().add("not-callable")
    with pytest.raises(TypeError):
        ans.Pipeline([None])

    def boom(_):
        raise RuntimeError("kaboom")

    with pytest.raises(RuntimeError, match="Pipeline operation 1"):
        ans.Pipeline([ans.grayscale, boom])(rgb())

    def bad_output(_):
        return np.zeros((0, 0), np.uint8)

    with pytest.raises(ValueError, match="Pipeline operation 0"):
        ans.Pipeline([bad_output])(rgb())


# --- read/save ------------------------------------------------------------

def test_read_save_roundtrip(tmp_path):
    img = rgb()
    path = tmp_path / "img.png"
    assert ans.save(img, path) == path
    assert np.array_equal(ans.read(path), img)
    assert np.array_equal(ans.read(str(path)), img)

    gpath = tmp_path / "gray.png"
    ans.save(gray(), gpath)
    assert ans.read(gpath).shape == (64, 64)

    onepath = tmp_path / "one.png"
    ans.save(np.full((8, 8, 1), 42, np.uint8), onepath)
    assert ans.read(onepath).shape == (8, 8)

    rgbapath = tmp_path / "rgba.png"
    rgba = np.zeros((8, 8, 4), np.uint8)
    rgba[..., 0] = 255
    rgba[..., 3] = 128
    ans.save(rgba, rgbapath)
    assert ans.read(rgbapath).shape == (8, 8, 3)  # converted to RGB

    with pytest.raises(FileNotFoundError):
        ans.read(tmp_path / "missing.png")
    with pytest.raises(TypeError):
        ans.read(123)
    with pytest.raises(TypeError):
        ans.save(img, 123)
    with pytest.raises(ValueError):
        ans.save(img, tmp_path / "noext")
    with pytest.raises(FileNotFoundError):
        ans.save(img, tmp_path / "nope" / "img.png")


def test_version_and_exports():
    assert ans.__version__ == "1.7.0"
    for name in ans.__all__:
        assert hasattr(ans, name), name
