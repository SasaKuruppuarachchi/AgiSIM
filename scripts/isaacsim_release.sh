# The Isaac Sim release AgiSIM is validated on, and where to find it. Sourced by the other scripts.
AGISIM_ISAACSIM_VERSION="6.3.0"
AGISIM_ISAACSIM_URL="https://downloads.isaacsim.nvidia.com"
AGISIM_ISAACSIM_ZIP="isaac-sim-standalone-${AGISIM_ISAACSIM_VERSION}-linux-x86_64.zip"
AGISIM_ISAACSIM_MD5="f201a20b7c42dec328d634c336eecb25"
AGISIM_ASSET_PREFIX="isaac-sim-assets-complete-${AGISIM_ISAACSIM_VERSION}"
AGISIM_ASSET_MD5=(  # parts 001..005
    60ea489da7db46e8460b3d873c0429b2 1a975ac4258e09a2248ce17429978cf2 a5fb69ac1a4395d75e90a4660be8a07f
    58c0cb5808849be393e876ff2bc1374e 7216df721f21a9c2c626ec8519afbc99)

# Install used by AgiSIM: AGISIM_ISAACSIM_PATH, else ~/isaacsim-<version>, else ISAACSIM_PATH, else ~/isaacsim.
# AGISIM_ISAACSIM_PATH lets AgiSIM use its own release while other projects keep ISAACSIM_PATH.
# examples/8_agipix_launch.py (_isaac_paths) applies the same order.
agisim_isaacsim_path() {
    local release="${HOME}/isaacsim-${AGISIM_ISAACSIM_VERSION}"
    if [[ -n "${AGISIM_ISAACSIM_PATH:-}" ]]; then echo "${AGISIM_ISAACSIM_PATH/#\~/$HOME}"
    elif [[ -x "${release}/python.sh" ]]; then echo "$release"
    else echo "${ISAACSIM_PATH:-${HOME}/isaacsim}"; fi
}

# Local asset pack for the install in $1: ISAACSIM_ASSET_ROOT, else the pack of its release, else the other one.
agisim_asset_root() {
    if [[ -n "${ISAACSIM_ASSET_ROOT:-}" ]]; then echo "${ISAACSIM_ASSET_ROOT/#\~/$HOME}"; return; fi
    local version dir versions="6.3 6.0"
    [[ "$(cat "${1:-$(agisim_isaacsim_path)}/VERSION" 2>/dev/null)" == 6.[0-2].* ]] && versions="6.0 6.3"
    for version in $versions; do
        for dir in Assets assets; do
            [[ -d "${HOME}/isaac_sim_assets/${dir}/Isaac/${version}/Isaac" ]] \
                && { echo "${HOME}/isaac_sim_assets/${dir}/Isaac/${version}"; return; }
        done
    done
    echo "${HOME}/isaac_sim_assets/Assets/Isaac/6.3"
}
