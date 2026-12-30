import h5py, numpy as np, openslide, pytest, torch
from pathmil import czi, tiling
from pathmil.features import extract


@pytest.fixture(scope="module")
def czi_path(tmp_path_factory):
    """4000 x 3000 px at 0.25 um/px, placed at a negative offset: white with one pink rectangle."""
    from pylibCZIrw import czi as lib
    img = np.full((3000, 4000, 3), 245, np.uint8)
    img[448:1792, 1344:3584] = (200, 120, 170)
    path = tmp_path_factory.mktemp("c") / "slide.czi"
    with lib.create_czi(str(path)) as doc:
        doc.write(data=np.ascontiguousarray(img[..., ::-1]), location=(-5000, 700))
        doc.write_metadata("t", scale_x=0.25e-6, scale_y=0.25e-6)
    return path


def test_czi_geometry_colour_and_resolution(czi_path):
    s = czi.open_slide(czi_path)
    assert s.dimensions == (4000, 3000)
    assert tiling.slide_mpp(s) == pytest.approx(0.25)
    xy, side = tiling.tile_coordinates(s, 224, 0.5)
    assert side == 448
    assert {tuple(c) for c in xy} == {(x, y) for x in range(1344, 3584, 448) for y in range(448, 1792, 448)}
    for mpp in (0.5, 1.0):
        n = int(224 * mpp / 0.25)
        t = np.asarray(tiling.read_tile(s, 1344, 448, n))
        assert t.shape == (224, 224, 3) and np.allclose(t.mean((0, 1)), (200, 120, 170), atol=3)
    assert np.asarray(tiling.read_tile(s, 0, 0, 448)).min() > 240
    s.close()


def test_czi_runs_through_extraction_with_workers(czi_path, tmp_path):
    from torchvision.transforms.functional import to_tensor
    net = torch.nn.Sequential(torch.nn.AdaptiveAvgPool2d(1), torch.nn.Flatten())
    n, _ = extract(czi_path, net, to_tensor, tmp_path / "f.h5", workers=2)
    with h5py.File(tmp_path / "f.h5") as f:
        assert n == 15 and np.allclose(f["features"][:], np.array([200, 120, 170]) / 255, atol=.02)


def test_other_formats_still_use_openslide(slide_path):
    assert isinstance(czi.open_slide(slide_path), openslide.OpenSlide)
