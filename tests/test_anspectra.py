import numpy as np

import anspectra as ans


def sample():
    img = np.zeros((64, 64, 3), dtype=np.uint8)
    img[16:48, 16:48] = [255, 0, 0]
    return img


def test_basic_ops():
    img = sample()
    assert ans.grayscale(img).shape == (64, 64)
    assert ans.resize(img, 32, 16).shape == (16, 32, 3)
    assert ans.edges(img).shape == (64, 64)
    assert set(np.unique(ans.threshold(img))).issubset({0, 255})
    assert ans.crop(img, 8, 8, 20, 10).shape == (10, 20, 3)


def test_pipeline():
    out = ans.Pipeline().add(ans.grayscale).add(ans.edges)(sample())
    assert out.shape == (64, 64)


def test_delta_reuses_unchanged_tiles():
    processor = ans.DeltaProcessor(ans.edges, tile=16, threshold=8)
    first = processor.process(sample())
    second = processor.process(sample())
    assert first.changed_tiles == first.total_tiles
    assert second.changed_tiles == 0
    assert second.saved_ratio == 1.0
    assert np.array_equal(first.image, second.image)


def test_delta_processes_only_changed_region():
    processor = ans.DeltaProcessor(ans.edges, tile=16, threshold=8)
    processor.process(sample())
    changed = sample()
    changed[0:8, 0:8] = [0, 255, 0]
    result = processor.process(changed)
    assert 0 < result.changed_tiles < result.total_tiles
