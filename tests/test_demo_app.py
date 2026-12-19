import io
from pathlib import Path

import matplotlib.image
import numpy as np
import pytest
from fastapi.testclient import TestClient

from cortexlocal_demo.app import create_app, curve_points, scan_list, slice_png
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
    assert client.get("/api/scans").json() == [
        {
            "id": "small",
            "name": "small phantom",
            "animal": None,
            "session": None,
            "label": None,
            "is_file": False,
        }
    ]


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


def test_check_names_the_contour_that_cannot_be_used(client: TestClient) -> None:
    loop = [[60, 20], [40, 22], [25, 40], [30, 44], [42, 30], [58, 27]]
    good = [[60, 20], [80, 22], [95, 40]]

    reply = client.post(
        "/api/scans/small/check",
        json={"contours": {"image_left/outer": loop, "image_right/outer": good}},
    )

    assert reply.status_code == 200
    problems = reply.json()["problems"]
    assert list(problems) == ["image_left/outer"]
    assert "like a loop" in problems["image_left/outer"]


def test_check_of_an_unknown_contour_gives_a_400(client: TestClient) -> None:
    reply = client.post("/api/scans/small/check", json={"contours": {"left": [[1, 1], [2, 2]]}})

    assert reply.status_code == 400
    assert "Unknown contour" in reply.json()["detail"]


def test_saving_a_loop_gives_a_400_that_names_the_contour(client: TestClient) -> None:
    loop = [[60, 20], [40, 22], [25, 40], [30, 44], [42, 30], [58, 27]]

    reply = client.put("/api/scans/small/slices/5", json={"contours": {"image_left/outer": loop}})

    assert reply.status_code == 400
    assert reply.json()["detail"].startswith("Left, outer: ")
    assert client.get("/api/scans/small").json()["slices"] == {}


def test_the_state_carries_no_problems_for_good_contours(
    client: TestClient, phantom: Phantom
) -> None:
    state = client.put("/api/scans/small/slices/5", json=_body(phantom, 5)).json()

    assert state["slices"]["5"]["problems"] == {}


@pytest.mark.parametrize("path", ["/", "/static/app.js", "/static/style.css"])
def test_the_page_and_its_files_are_checked_again_on_every_visit(
    client: TestClient, path: str
) -> None:
    assert client.get(path).headers["cache-control"] == "no-cache"


def test_the_lines_can_be_moved_for_the_scan_and_for_one_slice(client: TestClient) -> None:
    assert client.get("/api/scans/small/lines").json()["slices"] == {}

    client.put("/api/scans/small/lines", json={"vertical_x": 62.0, "horizontal_y": 70.0})
    reply = client.put(
        "/api/scans/small/lines",
        json={"vertical_x": 64.0, "horizontal_y": 70.0, "slice_index": 3},
    )

    assert reply.json() == {
        "scan": {"vertical_x": 62.0, "horizontal_y": 70.0, "angle_degrees": 0.0},
        "slices": {"3": {"vertical_x": 64.0, "horizontal_y": 70.0, "angle_degrees": 0.0}},
    }
    assert client.delete("/api/scans/small/lines/3").json()["slices"] == {}


def test_lines_outside_the_picture_give_a_readable_refusal(client: TestClient) -> None:
    reply = client.put("/api/scans/small/lines", json={"vertical_x": 900.0, "horizontal_y": 70.0})

    assert reply.status_code == 400
    assert "inside the picture" in reply.json()["detail"]


def test_a_cortexlocal_project_is_opened_and_downloaded(
    client: TestClient, phantom: Phantom
) -> None:
    contours = _body(phantom, 5)["contours"]
    project = {
        "format": "CortexLocal-1",
        "view": {"axis": 2, "swap": False, "flipx": False, "flipy": False},
        "contours": {
            "6": {
                "L": {"outer": contours["image_left/outer"]},
                "R": {"outer": contours["image_right/outer"]},
            }
        },
        "thickness_reference": "inner",
    }

    opened = client.post("/api/scans/small/cortexlocal", json=project)
    downloaded = client.get("/api/scans/small/cortexlocal").json()

    assert opened.json()["slices"]["5"]["status"] == "drawn"
    assert downloaded["thickness_reference"] == "inner"
    assert sorted(downloaded["contours"]["6"]) == ["L", "R"]


def test_downloading_a_project_before_opening_one_says_what_to_do(client: TestClient) -> None:
    reply = client.get("/api/scans/small/cortexlocal")

    assert reply.status_code == 400
    assert "Nothing is drawn on this scan yet" in reply.json()["detail"]


def test_a_proposal_is_marked_as_verified_and_back(client: TestClient, phantom: Phantom) -> None:
    client.put("/api/scans/small/slices/2", json=_body(phantom, 2))
    client.put("/api/scans/small/settings", json=_settings())
    client.post("/api/scans/small/propose")

    verified = client.post("/api/scans/small/slices/5/verified").json()
    back = client.delete("/api/scans/small/slices/5/verified").json()
    refused = client.post("/api/scans/small/slices/2/verified")

    assert verified["slices"]["5"]["status"] == "verified"
    assert back["slices"]["5"]["status"] in ("proposed", "to_check")
    assert refused.status_code == 400
    assert "holds no proposal" in refused.json()["detail"]


def test_the_lines_can_be_turned(client: TestClient) -> None:
    reply = client.put(
        "/api/scans/small/lines",
        json={"vertical_x": 62.0, "horizontal_y": 70.0, "angle_degrees": 8.5},
    )
    refused = client.put(
        "/api/scans/small/lines",
        json={"vertical_x": 62.0, "horizontal_y": 70.0, "angle_degrees": 80.0},
    )

    assert reply.json()["scan"]["angle_degrees"] == 8.5
    assert refused.status_code == 400


def test_scans_of_one_animal_are_listed_together_and_in_time(phantom: Phantom) -> None:
    names = ["237_Day7", "phantom (synthetic)", "236_Day7", "237_day1", "236_day1-2"]
    sources = [ScanSource(name.lower(), name, lambda: phantom.volume) for name in names]

    listed = scan_list(Workspace(sources))

    assert [scan["name"] for scan in listed] == [
        "236_day1-2",
        "236_Day7",
        "237_day1",
        "237_Day7",
        "phantom (synthetic)",
    ]
    assert listed[1]["label"] == "Animal 236, day 7"
    assert listed[1]["animal"] == "236"
    assert listed[1]["session"] == "day 7"
    assert listed[4]["label"] is None


def test_a_scan_copied_in_while_the_page_runs_is_listed_without_a_restart(
    phantom: Phantom, tmp_path: Path
) -> None:
    folder = tmp_path / "scans"
    folder.mkdir()
    workspace = Workspace([ScanSource("small", "small phantom", lambda: phantom.volume)])
    workspace.scan_folders = [folder]
    client = TestClient(create_app(workspace))
    assert [scan["name"] for scan in client.get("/api/scans").json()] == ["small phantom"]

    (folder / "236_Day7.nii.gz").write_bytes(b"a scan file")
    listed = client.get("/api/scans").json()

    assert [scan["name"] for scan in listed] == ["236_Day7.nii.gz", "small phantom"]
    assert listed[0]["is_file"] is True
    assert len(client.get("/api/scans").json()) == 2


def test_the_page_says_where_scans_go_only_when_it_has_no_password(
    phantom: Phantom, tmp_path: Path
) -> None:
    def session(password: str | None) -> dict:
        workspace = Workspace([ScanSource("small", "small phantom", lambda: phantom.volume)])
        workspace.scan_folders = [tmp_path]
        client = TestClient(create_app(workspace, password))
        if password:
            client.post("/login", json={"password": password})
        return client.get("/api/session").json()

    assert session(None)["scans_folder"] == str(tmp_path.resolve())
    assert session("a-long-password-1")["scans_folder"] is None
