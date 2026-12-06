import io
from pathlib import Path

import matplotlib.image
import numpy as np
import pytest
from fastapi.testclient import TestClient

from cortexlocal_demo.app import create_app, curve_points, slice_png
from cortexlocal_demo.workspace import ScanSource, Workspace
from cortexlocal_tracking.io import Volume, read_contour_set
from cortexlocal_tracking.phantom import Phantom, PhantomSpec, make_phantom

SPEC = PhantomSpec(shape=(120, 96, 12), voxel_size_mm=(0.2, 0.2, 0.6))


@pytest.fixture(scope="module")
def phantom() -> Phantom:
    return make_phantom(SPEC)


@pytest.fixture
def client(phantom: Phantom) -> TestClient:
    source = ScanSource("small", "small phantom", lambda: phantom.volume)
    return TestClient(create_app(Workspace([source])))


def _body(phantom: Phantom, slice_index: int) -> dict:
    return {
        "contours": {
            f"{side}/{boundary}": contour.points[::4].tolist()
            for (side, boundary), contour in phantom.truth.slices[slice_index].contours.items()
        }
    }


def _settings(method: str = "interpolate", lesion: tuple[int, ...] = ()) -> dict:
    return {"lesion_slices": list(lesion), "slice_range": [0, 11], "method": method}


def test_slice_png_puts_x_across_and_y_down() -> None:
    data = np.zeros((8, 6, 2))
    data[5, 2, 1] = 100.0
    data[0, 0, 0] = 100.0

    picture = matplotlib.image.imread(io.BytesIO(slice_png(Volume(data, (0.1, 0.1, 0.5)), 1)))

    assert picture.shape[:2] == (6, 8)
    assert picture[2, 5, 0] == 1.0
    assert picture[0, 0, 0] == 0.0


def test_slice_png_rejects_a_slice_outside_the_scan() -> None:
    with pytest.raises(IndexError, match="slices 0 to 1"):
        slice_png(Volume(np.zeros((4, 4, 2)), (0.1, 0.1, 0.5)), 2)


def test_curve_points_start_and_end_on_the_control_points() -> None:
    points = np.array([[1.0, 1.0], [4.0, 3.0], [9.0, 2.0]])

    curve = curve_points(points, (0.1, 0.1))

    assert curve[0] == [1.0, 1.0]
    assert curve[-1] == [9.0, 2.0]
    assert len(curve) == 25


def test_the_scan_list_names_every_scan(client: TestClient) -> None:
    assert client.get("/api/scans").json() == [{"id": "small", "name": "small phantom"}]


def test_a_new_scan_reports_its_shape_and_no_slices(client: TestClient) -> None:
    state = client.get("/api/scans/small").json()

    assert state["shape"] == [120, 96, 12]
    assert state["slice_range"] == [0, 11]
    assert state["methods"] == ["interpolate", "carry"]
    assert state["slices"] == {}
    assert not state["has_proposals"]


def test_an_unknown_scan_gives_a_404_with_a_message(client: TestClient) -> None:
    reply = client.get("/api/scans/other")

    assert reply.status_code == 404
    assert "Pick one from the list" in reply.json()["detail"]


def test_a_slice_image_is_a_png(client: TestClient) -> None:
    reply = client.get("/api/scans/small/slices/3.png")

    assert reply.status_code == 200
    assert reply.headers["content-type"] == "image/png"
    assert matplotlib.image.imread(io.BytesIO(reply.content)).shape[:2] == (96, 120)


def test_a_slice_image_outside_the_scan_gives_a_404(client: TestClient) -> None:
    assert client.get("/api/scans/small/slices/12.png").status_code == 404


def test_saving_a_slice_returns_its_points_and_its_curve(
    client: TestClient, phantom: Phantom
) -> None:
    body = _body(phantom, 5)

    state = client.put("/api/scans/small/slices/5", json=body).json()

    saved = state["slices"]["5"]
    assert saved["status"] == "drawn"
    outer = saved["contours"]["image_left/outer"]
    np.testing.assert_allclose(outer["points"], body["contours"]["image_left/outer"], atol=0.006)
    assert len(outer["curve"]) > len(outer["points"])
    assert outer["curve"][0] == outer["points"][0]


def test_a_slice_that_cannot_be_saved_gives_a_400_with_the_reason(client: TestClient) -> None:
    reply = client.put(
        "/api/scans/small/slices/5", json={"contours": {"image_left/outer": [[1, 2]]}}
    )

    assert reply.status_code == 400
    assert "at least two" in reply.json()["detail"]


def test_the_whole_session_draw_propose_correct_and_download(
    client: TestClient, phantom: Phantom, tmp_path: Path
) -> None:
    for k in (3, 8):
        client.put(f"/api/scans/small/slices/{k}", json=_body(phantom, k))
    client.put("/api/scans/small/settings", json=_settings(lesion=(6,)))

    proposed = client.post("/api/scans/small/propose").json()

    assert sorted(int(k) for k in proposed["slices"]) == list(range(12))
    assert proposed["has_proposals"]
    assert proposed["lesion_slices"] == [6]
    assert "lesion" in proposed["slices"]["6"]["check_reasons"]
    assert proposed["slices"]["0"]["status"] == "to_check"

    corrected = client.put("/api/scans/small/slices/5", json=_body(phantom, 5)).json()

    assert corrected["slices"]["5"]["status"] == "drawn"
    assert corrected["slices"]["0"] == proposed["slices"]["0"]
    assert corrected["slices"]["4"] != proposed["slices"]["4"]

    download = client.get("/api/scans/small/download")
    path = tmp_path / "download.json"
    path.write_bytes(download.content)

    assert "attachment" in download.headers["content-disposition"]
    contour_set = read_contour_set(path)
    assert sorted(contour_set.slices) == list(range(12))
    assert contour_set.lesion_slices == frozenset({6})


def test_proposing_with_nothing_drawn_gives_a_400(client: TestClient) -> None:
    reply = client.post("/api/scans/small/propose")

    assert reply.status_code == 400
    assert "Draw the contours of at least one slice" in reply.json()["detail"]


def test_settings_that_make_no_sense_give_a_400(client: TestClient) -> None:
    reply = client.put("/api/scans/small/settings", json=_settings(method="guess"))

    assert reply.status_code == 400
    assert "Unknown method" in reply.json()["detail"]


def test_removing_a_slice_and_resetting(client: TestClient, phantom: Phantom) -> None:
    for k in (3, 8):
        client.put(f"/api/scans/small/slices/{k}", json=_body(phantom, k))

    after_removal = client.delete("/api/scans/small/slices/8").json()
    after_reset = client.post("/api/scans/small/reset").json()

    assert list(after_removal["slices"]) == ["3"]
    assert after_reset["slices"] == {}


def test_the_curve_of_points_being_drawn(client: TestClient) -> None:
    reply = client.post("/api/scans/small/curve", json={"points": [[1, 1], [4, 3], [9, 2]]})

    assert reply.status_code == 200
    assert len(reply.json()["curve"]) == 25


def test_the_curve_of_a_single_point_gives_a_400(client: TestClient) -> None:
    reply = client.post("/api/scans/small/curve", json={"points": [[1, 1]]})

    assert reply.status_code == 400


def test_the_page_and_its_files_are_served(client: TestClient) -> None:
    page = client.get("/")
    script = client.get("/static/app.js")
    styles = client.get("/static/style.css")

    assert page.status_code == 200
    assert "trial page" in page.text
    assert 'src="/static/app.js"' in page.text
    assert script.status_code == 200
    assert styles.status_code == 200
