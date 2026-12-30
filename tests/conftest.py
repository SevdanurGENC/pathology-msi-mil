import numpy as np, pytest, tifffile


@pytest.fixture(scope="session")
def slide_path(tmp_path_factory):
    """A 4096 x 4096 tiled pyramid at 0.25 um/px: white, with one pink 2048 px square."""
    rng = np.random.default_rng(0)
    img = np.full((4096, 4096, 3), 245, np.uint8)
    img[1024:3072, 1024:3072] = np.clip(rng.normal((200, 120, 170), 12, (2048, 2048, 3)), 0, 255)
    path = tmp_path_factory.mktemp("s") / "slide.tif"
    with tifffile.TiffWriter(path) as t:
        for lv in range(3):
            step = 2 ** lv
            t.write(img[::step, ::step], tile=(256, 256), photometric="rgb",
                    compression="deflate", resolution=(40000 / step,) * 2,
                    resolutionunit="CENTIMETER", subfiletype=int(lv > 0))
    return path
