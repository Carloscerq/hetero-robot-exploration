#!/usr/bin/env bash
# Regenerate the locked requirements for both tiers of docs/PLAN.md §2 from
# requirements/mrexp.in.
#
# One lock, mrexp.txt, serves both interpreters: Python 3.12 (ROS 2 Jazzy's,
# inside the image) and Python 3.14 (this Ubuntu 26.04 host, where the grid-sim
# sweeps and the rclpy-free unit tests run -- §2, §9). It is resolved in uv's
# universal mode with 3.12 as the floor, so any version that ever has to differ
# between the two gets an environment marker instead of a second file. Both
# tiers therefore provably run the same solver versions, which is what makes
# the cross-tier agreement in §2 a result rather than a coincidence.
#
# uv runs from its published image, so no uv install is needed on the host and
# the lock does not depend on whichever Python the host happens to have. Pin
# UV_VERSION deliberately: the resolver version is part of what makes a lock
# reproducible.
#
#   ./requirements/compile.sh            # recompile both locks
#   ./requirements/compile.sh --upgrade  # let versions move within mrexp.in
#
set -euo pipefail

UV_VERSION="${UV_VERSION:-0.13.7}"
UV_IMAGE="ghcr.io/astral-sh/uv:${UV_VERSION}-debian-slim"
REQ_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# uv runs as the host user so the locks are not written as root; its cache
# therefore has to be a writable bind mount.
UV_CACHE_HOST="${UV_CACHE_HOST:-${XDG_CACHE_HOME:-${HOME}/.cache}/uv}"
mkdir -p "${UV_CACHE_HOST}"

run_uv() {
    docker run --rm \
        --user "$(id -u):$(id -g)" \
        -e HOME=/uv-cache -e UV_CACHE_DIR=/uv-cache \
        -v "${UV_CACHE_HOST}:/uv-cache" \
        -v "${REQ_DIR}:/req" -w /req \
        "${UV_IMAGE}" uv "$@"
}

echo "== requirements/mrexp.txt (universal, python >=3.12)"
run_uv pip compile mrexp.in \
    --output-file mrexp.txt \
    --universal \
    --python-version 3.12 \
    --generate-hashes \
    --no-strip-extras \
    --custom-compile-command "./requirements/compile.sh" \
    "$@"

echo
echo "done."
echo "  container: rebuild the image (docker build) -- it installs mrexp.txt"
echo "  host:      uv venv --python 3.14 .venv && uv pip sync requirements/mrexp.txt"
