import h5py, numpy as np, openslide, pytest, torch
from pathmil import evaluation as ev, mil, stain, tiling
from pathmil.features import extract


def test_tiles_cover_tissue_only(slide_path):
    s = openslide.OpenSlide(str(slide_path))
    assert tiling.slide_mpp(s) == pytest.approx(0.25, rel=1e-3)
    xy, side = tiling.tile_coordinates(s, 224, 0.5)
    assert side == 448
    mid = xy + side / 2
    assert len(xy) >= 9 and (mid > 1024).all() and (mid < 3072).all()


def test_tile_has_requested_size_and_colour(slide_path):
    s = openslide.OpenSlide(str(slide_path))
    t = np.asarray(tiling.read_tile(s, 1344, 1344, 448))
    assert t.shape == (224, 224, 3)
    assert np.allclose(t.mean((0, 1)), (200, 120, 170), atol=3)


def test_missing_resolution_is_an_error():
    class S: properties = {}
    with pytest.raises(ValueError):
        tiling.slide_mpp(S())
    assert tiling.slide_mpp(S(), 0.25) == 0.25


def test_extract_writes_one_row_per_tile(slide_path, tmp_path):
    from torchvision.transforms.functional import to_tensor
    net = torch.nn.Sequential(torch.nn.AdaptiveAvgPool2d(1), torch.nn.Flatten())
    n, sec = extract(slide_path, net, to_tensor, tmp_path / "f.h5", workers=0)
    with h5py.File(tmp_path / "f.h5") as f:
        assert f["features"].shape == (n, 3) and f["coords"].shape == (n, 2)
    assert sec > 0


def test_no_patient_on_both_sides():
    p = np.repeat(np.arange(60), 3); y = np.repeat(np.arange(60) % 4 == 0, 3).astype(int)
    for tr, te in ev.patient_folds(y, p):
        assert not set(p[tr]) & set(p[te]) and 0 < y[te].mean() < 1


def test_patient_bags_merge_slides():
    bags, ids = mil.patient_bags([np.ones((2, 4)), np.ones((3, 4)), np.ones((1, 4))], ["a", "b", "a"])
    assert ids == ["a", "b"] and [len(b) for b in bags] == [3, 3]


def test_attention_sums_to_one_and_ignores_tile_order():
    m = mil.MIL(8).eval(); x = torch.randn(50, 8); i = torch.randperm(50)
    (l1, a1), (l2, a2) = m(x), m(x[i])
    assert a1.sum().item() == pytest.approx(1, abs=1e-5)
    assert l1.item() == pytest.approx(l2.item(), abs=1e-4) and torch.allclose(a1[i], a2, atol=1e-5)


def test_learns_a_sparse_signal():
    rng = np.random.default_rng(0); y = np.arange(80) % 2; d = np.zeros(16); d[0] = 6
    bags = []
    for t in y:
        b = rng.normal(size=(60, 16)); b[:4] += t * d; bags.append(b.astype(np.float32))
    m = mil.fit(bags[:50], y[:50])
    assert ev.roc_auc_score(y[50:], mil.predict(m, bags[50:])) > 0.9


def test_auc_interval_and_standard_error_agree():
    rng = np.random.default_rng(1); y = np.r_[np.ones(60), np.zeros(240)]
    p = rng.normal(size=300) + y * 1.5
    auc, lo, hi = ev.bootstrap_auc(y, p)
    assert lo < auc < hi
    assert (hi - lo) / 3.92 == pytest.approx(ev.hanley_mcneil_se(auc, 60, 240), rel=0.35)


def test_calibration_error():
    assert ev.expected_calibration_error([0, 0, 1, 1], [0, 0, 1, 1]) == 0
    assert ev.expected_calibration_error([0, 0], [.95, .95]) == pytest.approx(.95)


def test_stain_normalisation_hits_target_and_keeps_background():
    from skimage.color import rgb2lab
    rng = np.random.default_rng(0)
    im = np.clip(rng.normal((190, 120, 170), 6, (64, 64, 3)), 0, 255).astype(np.uint8); im[:8] = 250
    out = stain.reinhard(im, np.array([60, 20, -10.]), np.array([3, 2, 2.]))
    assert np.allclose(rgb2lab(out[8:] / 255).mean((0, 1)), [60, 20, -10], atol=1)
    assert (out[:8] == 250).all()


def test_threshold_reaches_target_sensitivity():
    rng = np.random.default_rng(0); y = np.r_[np.ones(40), np.zeros(160)]; p = rng.normal(size=200) + y
    t = ev.threshold_for_sensitivity(y, p, .95)
    assert ev.sens_spec(y, p, t)[0] >= .95
    assert ev.sens_spec(y, p, t + 1e-9)[0] < .95


def test_local_threshold_study_tests_on_other_patients():
    rng = np.random.default_rng(0); y = np.r_[np.ones(80), np.zeros(720)]; p = rng.normal(size=800) + 1.5 * y
    s50, _ = ev.local_threshold_study(y, p, 50); s400, _ = ev.local_threshold_study(y, p, 400)
    assert s400.std() < s50.std()
    with pytest.raises(ValueError):
        ev.local_threshold_study(y, p, 800)


def test_train_script_end_to_end(tmp_path):
    import json, subprocess, sys
    rng = np.random.default_rng(0); d = np.zeros(16); d[0] = 5
    for name, n, shift in (("dev", 60, 0.), ("ext", 40, .3)):
        rows = ["slide,patient,label"]; (tmp_path / name).mkdir()
        for p in range(n):
            y = p % 3 == 0
            for s in range(1 + p % 2):
                x = rng.normal(size=(40, 16)) + shift; x[:4] += y * d
                with h5py.File(tmp_path / name / f"{name}{p}_{s}.h5", "w") as f: f["features"] = x.astype("f4")
                rows.append(f"{name}{p}_{s},{name}{p},{int(y)}")
        (tmp_path / f"{name}.csv").write_text("\n".join(rows))
    a = [sys.executable, "scripts/train_eval.py", "--dev", tmp_path / "dev", "--dev-labels", tmp_path / "dev.csv",
         "--ext", tmp_path / "ext", "--ext-labels", tmp_path / "ext.csv", "--out", tmp_path / "r.json",
         "--folds", "3", "--seeds", "1", "--epochs", "15"]
    subprocess.run([str(v) for v in a], check=True)
    r = json.loads((tmp_path / "r.json").read_text())
    assert r["development"]["patients"] == 60 and r["external"]["patients"] == 40
    assert r["external"]["auroc"][0] > .8


@pytest.mark.parametrize("key", ["resnet50", "dinov2_vitl14"])
def test_transform_matches_encoder_input(key):
    from PIL import Image
    from pathmil.features import load_encoder
    model, tf = load_encoder(key, pretrained=False)
    x = tf(Image.new("RGB", (224, 224)))
    assert x.shape == (3, 224, 224)
    with torch.inference_mode(): assert model(x[None]).ndim == 2


def test_tcga_label_rule():
    import runpy
    label = runpy.run_path("scripts/get_tcga_labels.py")["label"]
    assert label(.9, 30) == 1 and label(.2, 0) == 0
    assert label(.9, 0) is None and label(float("nan"), 30) is None


def test_download_survives_dropped_connections(tmp_path):
    import hashlib, socket, struct, threading
    from http.server import BaseHTTPRequestHandler, HTTPServer
    from pathmil.download import fetch
    body, calls = b"x" * 300000, []

    class H(BaseHTTPRequestHandler):
        def log_message(self, *a): pass
        def do_GET(self):
            calls.append(1)
            if len(calls) == 1:      # reset before any reply, as seen with the GDC
                self.connection.setsockopt(socket.SOL_SOCKET, socket.SO_LINGER, struct.pack("ii", 1, 0))
                self.connection.close(); return
            self.send_response(200); self.send_header("Content-Length", str(len(body))); self.end_headers()
            self.wfile.write(body[:1000] if len(calls) == 2 else body)   # then a truncated reply

    srv = HTTPServer(("127.0.0.1", 0), H); threading.Thread(target=srv.serve_forever, daemon=True).start()
    dst = fetch(f"http://127.0.0.1:{srv.server_port}/f", tmp_path / "a.svs", hashlib.md5(body).hexdigest(), wait=0)
    srv.shutdown()
    assert dst.read_bytes() == body and len(calls) == 3 and list(tmp_path.iterdir()) == [dst]
