#!/usr/bin/env bash
# Install the Isaac Sim release AgiSIM is validated on, next to any other install, and set it up for AgiSIM.
#   scripts/install_isaacsim.sh [--path DIR] [--downloads DIR] [--with-assets]
# Needs 12 GB for the download and 26 GB for the install (assets: see get_isaac_assets.sh).
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${SCRIPT_DIR}/isaacsim_release.sh"
TARGET="${HOME}/isaacsim-${AGISIM_ISAACSIM_VERSION}"; DOWNLOADS="${HOME}/Downloads/isaacsim"; WITH_ASSETS=false
while [[ $# -gt 0 ]]; do
    case "$1" in
        --path) TARGET="$2"; shift 2 ;;
        --downloads) DOWNLOADS="$2"; shift 2 ;;
        --with-assets) WITH_ASSETS=true; shift ;;
        -h|--help) sed -n '2,4p' "${BASH_SOURCE[0]}"; exit 0 ;;
        *) echo "Unknown option: $1" >&2; exit 1 ;;
    esac
done
for tool in curl unzip md5sum; do command -v "$tool" >/dev/null || { echo "Missing tool: $tool" >&2; exit 1; }; done

if [[ -x "${TARGET}/python.sh" ]]; then
    echo "[1/3] Already installed: ${TARGET} ($(cat "${TARGET}/VERSION"))"
else
    [[ -e "$TARGET" ]] && { echo "${TARGET} exists but is not a complete install; move it away first." >&2; exit 1; }
    mkdir -p "$DOWNLOADS"; zip="${DOWNLOADS}/${AGISIM_ISAACSIM_ZIP}"
    echo "[1/3] Downloading ${AGISIM_ISAACSIM_ZIP}"
    if ! echo "${AGISIM_ISAACSIM_MD5}  ${zip}" | md5sum -c --status 2>/dev/null; then
        curl -fL -C - --retry 10 --retry-delay 10 -o "$zip" "${AGISIM_ISAACSIM_URL}/${AGISIM_ISAACSIM_ZIP}"
        echo "${AGISIM_ISAACSIM_MD5}  ${zip}" | md5sum -c -
    fi
    # Extract to a temporary folder, so an interrupted run never looks like a complete install.
    rm -rf "${TARGET}.partial"; mkdir -p "${TARGET}.partial"; unzip -q "$zip" -d "${TARGET}.partial"
    mv "${TARGET}.partial" "$TARGET"
fi

echo "[2/3] Setting up AgiSIM in ${TARGET}"
[[ "$WITH_ASSETS" == true ]] && "${SCRIPT_DIR}/get_isaac_assets.sh" --downloads "$DOWNLOADS"
"${SCRIPT_DIR}/setup_isaacsim.sh" --path "$TARGET"

echo "[3/3] Done. The first start compiles shaders for about 10 minutes (once per release)."
