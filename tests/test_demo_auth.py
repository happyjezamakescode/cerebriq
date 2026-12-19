import pytest
from fastapi.testclient import TestClient

from cortexlocal_demo.app import create_app
from cortexlocal_demo.auth import (
    LOCKOUT_SECONDS,
    MAX_FAILED_ATTEMPTS,
    SESSION_COOKIE,
    LoginGuard,
    TooManyAttemptsError,
)
from cortexlocal_demo.workspace import ScanSource, Workspace
from cortexlocal_tracking.phantom import PhantomSpec, make_phantom

PASSWORD = "a-test-password"


class _Clock:
    def __init__(self) -> None:
        self.now = 1000.0

    def __call__(self) -> float:
        return self.now


def _workspace() -> Workspace:
    spec = PhantomSpec(shape=(60, 48, 4), voxel_size_mm=(0.2, 0.2, 0.6))
    return Workspace([ScanSource("small", "small phantom", lambda: make_phantom(spec).volume)])


@pytest.fixture
def client() -> TestClient:
    return TestClient(create_app(_workspace(), PASSWORD), follow_redirects=False)


@pytest.fixture
def open_client() -> TestClient:
    return TestClient(create_app(_workspace()), follow_redirects=False)


def test_the_right_password_opens_a_session() -> None:
    guard = LoginGuard(PASSWORD)

    token = guard.log_in(PASSWORD)

    assert guard.is_logged_in(token)
    assert not guard.is_logged_in("another-token")
    assert not guard.is_logged_in(None)


def test_each_login_gets_its_own_session() -> None:
    guard = LoginGuard(PASSWORD)

    assert guard.log_in(PASSWORD) != guard.log_in(PASSWORD)


def test_a_wrong_password_is_refused() -> None:
    with pytest.raises(ValueError, match="not the password"):
        LoginGuard(PASSWORD).log_in("a-test-passwor")


def test_logging_out_closes_the_session() -> None:
    guard = LoginGuard(PASSWORD)
    token = guard.log_in(PASSWORD)

    guard.log_out(token)

    assert not guard.is_logged_in(token)


def test_repeated_wrong_passwords_suspend_logging_in_for_a_while() -> None:
    clock = _Clock()
    guard = LoginGuard(PASSWORD, clock)
    for _ in range(MAX_FAILED_ATTEMPTS):
        with pytest.raises(ValueError, match="not the password"):
            guard.log_in("wrong")

    with pytest.raises(TooManyAttemptsError, match="Try again in 5 minutes"):
        guard.log_in(PASSWORD)

    clock.now += LOCKOUT_SECONDS + 1
    assert guard.is_logged_in(guard.log_in(PASSWORD))


def test_a_right_password_forgets_the_earlier_wrong_ones() -> None:
    guard = LoginGuard(PASSWORD)
    for _ in range(MAX_FAILED_ATTEMPTS - 1):
        with pytest.raises(ValueError):
            guard.log_in("wrong")
    guard.log_in(PASSWORD)

    with pytest.raises(ValueError, match="not the password"):
        guard.log_in("wrong")


@pytest.mark.parametrize(
    ("method", "path"),
    [
        ("get", "/api/scans"),
        ("get", "/api/scans/small"),
        ("get", "/api/scans/small/slices/1.png"),
        ("get", "/api/scans/small/download"),
        ("post", "/api/scans/small/propose"),
        ("post", "/api/scans/small/reset"),
        ("get", "/api/session"),
        ("get", "/static/app.js"),
    ],
)
def test_nothing_but_the_login_page_is_served_before_logging_in(
    client: TestClient, method: str, path: str
) -> None:
    reply = getattr(client, method)(path)

    assert reply.status_code == 401
    assert reply.json() == {"detail": "Not authenticated"}


def test_the_page_sends_a_visitor_to_the_login_page(client: TestClient) -> None:
    reply = client.get("/")

    assert reply.status_code == 303
    assert reply.headers["location"] == "/login"


def test_the_login_page_and_its_styles_are_open(client: TestClient) -> None:
    assert "Log in" in client.get("/login").text
    assert client.get("/static/style.css").status_code == 200


def test_a_wrong_password_gives_a_401_and_no_cookie(client: TestClient) -> None:
    reply = client.post("/login", json={"password": "wrong"})

    assert reply.status_code == 401
    assert "not the password" in reply.json()["detail"]
    assert SESSION_COOKIE not in reply.cookies
    assert client.get("/api/scans").status_code == 401


def test_the_right_password_gives_a_cookie_that_opens_the_page(client: TestClient) -> None:
    reply = client.post("/login", json={"password": PASSWORD})

    cookie = reply.headers["set-cookie"].lower()
    assert reply.status_code == 200
    assert "httponly" in cookie
    assert "samesite=strict" in cookie
    assert client.get("/api/scans").status_code == 200
    assert client.get("/").status_code == 200
    assert client.get("/api/session").json() == {"login_required": True, "scans_folder": None}


def test_the_cookie_is_marked_secure_when_the_visitor_came_over_https() -> None:
    client = TestClient(create_app(_workspace(), PASSWORD), base_url="https://testserver")

    reply = client.post("/login", json={"password": PASSWORD})

    assert "secure" in reply.headers["set-cookie"].lower()


def test_logging_out_closes_the_page_again(client: TestClient) -> None:
    client.post("/login", json={"password": PASSWORD})

    client.post("/logout")

    assert client.get("/api/scans").status_code == 401


def test_too_many_wrong_passwords_give_a_429(client: TestClient) -> None:
    for _ in range(MAX_FAILED_ATTEMPTS):
        client.post("/login", json={"password": "wrong"})

    reply = client.post("/login", json={"password": PASSWORD})

    assert reply.status_code == 429
    assert "Try again" in reply.json()["detail"]


def test_without_a_password_the_page_is_open_on_this_computer(open_client: TestClient) -> None:
    assert open_client.get("/api/scans").status_code == 200
    assert open_client.get("/api/session").json() == {"login_required": False, "scans_folder": None}
    assert open_client.get("/login").status_code == 303


@pytest.mark.parametrize("header", ["cf-connecting-ip", "x-forwarded-for"])
def test_without_a_password_the_page_refuses_to_be_shared(
    open_client: TestClient, header: str
) -> None:
    reply = open_client.get("/api/scans", headers={header: "203.0.113.7"})

    assert reply.status_code == 403
    assert "cannot be shared" in reply.json()["detail"]
