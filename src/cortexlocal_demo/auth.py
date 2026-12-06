"""The login of the trial page: one shared password and a session cookie."""

import hmac
import math
import secrets
import time
from collections.abc import Callable
from dataclasses import dataclass, field

SESSION_COOKIE = "cortexlocal_session"

# After this many wrong passwords in a row, nobody can log in for a while. It
# keeps a stranger who has the link from trying passwords at speed.
MAX_FAILED_ATTEMPTS = 8
LOCKOUT_SECONDS = 300.0


class TooManyAttemptsError(Exception):
    """Raised while logging in is suspended after repeated wrong passwords."""


@dataclass
class LoginGuard:
    """Checks the shared password and remembers who has logged in.

    Sessions live in memory, so restarting the server logs everyone out.

    Attributes:
        password: The shared password.
        clock: Gives the time in seconds. Replaced in tests.
    """

    password: str
    clock: Callable[[], float] = time.monotonic
    _sessions: set[str] = field(default_factory=set, repr=False)
    _failures: int = field(default=0, repr=False)
    _locked_until: float = field(default=0.0, repr=False)

    def log_in(self, attempt: str) -> str:
        """Open a session if the password is right.

        Args:
            attempt: The password that was typed.

        Returns:
            The token of the new session, to be kept in a cookie.

        Raises:
            TooManyAttemptsError: If logging in is suspended.
            ValueError: If the password is wrong.
        """
        remaining = self._locked_until - self.clock()
        if remaining > 0:
            raise TooManyAttemptsError(
                f"Too many wrong passwords. Try again in {math.ceil(remaining / 60)} minutes."
            )
        if not hmac.compare_digest(attempt.encode(), self.password.encode()):
            self._failures += 1
            if self._failures >= MAX_FAILED_ATTEMPTS:
                self._failures = 0
                self._locked_until = self.clock() + LOCKOUT_SECONDS
            raise ValueError("That is not the password.")
        self._failures = 0
        token = secrets.token_urlsafe(32)
        self._sessions.add(token)
        return token

    def is_logged_in(self, token: str | None) -> bool:
        """Tell whether a cookie value belongs to an open session.

        Args:
            token: The value of the session cookie, if any.

        Returns:
            Whether the session is open.
        """
        return token is not None and token in self._sessions

    def log_out(self, token: str | None) -> None:
        """Close a session.

        Args:
            token: The value of the session cookie, if any.
        """
        self._sessions.discard(token)
