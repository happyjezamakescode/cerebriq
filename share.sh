#!/bin/sh
# Start the trial page with a temporary public address and print the link.
# The link works while this computer is on and the page is running.
# Stop sharing with: docker compose --profile share down
set -eu
cd "$(dirname "$0")"

# The page is never shared without a password of its own. The page itself also
# refuses visitors from a tunnel when it has none.
password=$(grep -E '^PAGE_PASSWORD=' .env 2>/dev/null | tail -n 1 | cut -d= -f2- || true)
if [ -z "$password" ] || [ "$password" = "change-me" ] || [ "${#password}" -lt 12 ]; then
    echo "Set PAGE_PASSWORD in the .env file first: your own password of 12 characters or more." >&2
    echo "See .env.example for the format." >&2
    exit 1
fi

# Only the page and its tunnel are started. The notebook demo is not part of sharing.
docker compose --profile share up --detach --build page
# A tunnel left over from before a restart keeps an address that no longer
# works, so the tunnel always starts afresh.
docker compose --profile share up --detach --force-recreate --no-deps tunnel

echo "Waiting for the public address..."
attempt=0
while [ "$attempt" -lt 60 ]; do
    link=$(docker compose --profile share logs tunnel 2>/dev/null \
        | grep -o 'https://[a-z0-9-]*\.trycloudflare\.com' | tail -n 1 || true)
    if [ -n "$link" ]; then
        echo
        echo "The page is shared at: $link"
        echo "Send the link and the password separately. Anyone with both can see the scans."
        echo "Stop sharing with: docker compose --profile share down"
        exit 0
    fi
    attempt=$((attempt + 1))
    sleep 1
done

echo "No public address appeared. Look at the messages with:" >&2
echo "  docker compose --profile share logs tunnel" >&2
exit 1
