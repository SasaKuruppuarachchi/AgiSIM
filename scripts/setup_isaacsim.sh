#!/usr/bin/env bash
set -euo pipefail

# ANSI Color Codes
C_RESET="\033[0m"
C_BOLD="\033[1m"
C_GREEN="\033[0;32m"
C_YELLOW="\033[0;33m"
C_CYAN="\033[0;36m"
C_RED="\033[0;31m"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
AGISIM_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"

source "${SCRIPT_DIR}/isaacsim_release.sh"
DEFAULT_ISAACSIM_PATH="$(agisim_isaacsim_path)"

# ---------------------------------------------------------
# Usage / Help
# ---------------------------------------------------------
show_help() {
    echo -e "${C_BOLD}Usage:${C_RESET} $0 [ISAACSIM_PATH] [OPTIONS]"
    echo ""
    echo "Options:"
    echo "  -p, --path PATH    Path to Isaac Sim installation (default: ${DEFAULT_ISAACSIM_PATH})"
    echo "  -h, --help         Show this help message"
    echo ""
    echo "Environment Variables:"
    echo "  AGISIM_ISAACSIM_PATH  Isaac Sim used by AgiSIM (see scripts/isaacsim_release.sh)"
    echo "  ISAACSIM_ASSET_ROOT   Local asset root (default: newest pack in ~/isaac_sim_assets)"
}

# ---------------------------------------------------------
# Parse Arguments
# ---------------------------------------------------------
INPUT_PATH=""
while [[ $# -gt 0 ]]; do
    case "$1" in
        -h|--help)
            show_help
            exit 0
            ;;
        -p|--path)
            INPUT_PATH="$2"
            shift 2
            ;;
        --skip-assets|--skip-alias) shift ;;  # accepted for older callers; both are the default now
        *)
            if [ -z "$INPUT_PATH" ]; then
                INPUT_PATH="$1"
                shift
            else
                echo -e "${C_RED}[ERROR] Unknown option: $1${C_RESET}"
                show_help
                exit 1
            fi
            ;;
    esac
done

# ---------------------------------------------------------
# Step 0: Resolve Isaac Sim Installation Path
# ---------------------------------------------------------
ISAACSIM_PATH="${INPUT_PATH:-$DEFAULT_ISAACSIM_PATH}"

# Expand tilde if present
ISAACSIM_PATH="${ISAACSIM_PATH/#\~/$HOME}"
export ISAACSIM_PATH

echo -e "\n${C_BOLD}${C_GREEN}=============================================${C_RESET}"
echo -e "${C_BOLD}${C_GREEN}       Isaac Sim Customization Setup         ${C_RESET}"
echo -e "${C_BOLD}${C_GREEN}=============================================${C_RESET}"
echo -e "${C_BOLD}Isaac Sim Path :${C_RESET} ${ISAACSIM_PATH}"
echo -e "${C_BOLD}AgiSIM Root    :${C_RESET} ${AGISIM_DIR}\n"

[ -x "${ISAACSIM_PATH}/python.sh" ] || { echo -e "${C_RED}[ERROR] No Isaac Sim at ${ISAACSIM_PATH}. Run scripts/install_isaacsim.sh.${C_RESET}"; exit 1; }

# ---------------------------------------------------------
# Step 1: Point Isaac Sim at the local asset pack
# ---------------------------------------------------------
echo -e "${C_CYAN}${C_BOLD}[Step 1/4] Local asset pack...${C_RESET}"
ISAACSIM_ASSET_ROOT="$(agisim_asset_root "$ISAACSIM_PATH")"; export ISAACSIM_ASSET_ROOT
if [[ "$ISAACSIM_ASSET_ROOT" != /* || ! -d "${ISAACSIM_ASSET_ROOT}/Isaac" ]]; then
    echo -e "${C_RED}[ERROR] Asset pack not found: ${ISAACSIM_ASSET_ROOT}. Run scripts/get_isaac_assets.sh.${C_RESET}"
    exit 1
fi
KIT_FILE="${ISAACSIM_PATH}/apps/isaacsim.exp.base.kit"
CURRENT_ROOT="$(sed -n 's/^persistent\.isaac\.asset_root\.default = "\(.*\)"$/\1/p' "$KIT_FILE" | tail -n1)"
if [ "$CURRENT_ROOT" = "$ISAACSIM_ASSET_ROOT" ]; then
    echo -e "${C_GREEN}[SKIP] Asset root already set:${C_RESET} ${CURRENT_ROOT}"
elif [ -n "$CURRENT_ROOT" ]; then
    sed -i "s|\"${CURRENT_ROOT}|\"${ISAACSIM_ASSET_ROOT}|g" "$KIT_FILE"
    echo -e "${C_GREEN}[OK] Asset root changed:${C_RESET} ${CURRENT_ROOT} -> ${ISAACSIM_ASSET_ROOT}"
else
    [ -f "${KIT_FILE}.bak" ] || cp "$KIT_FILE" "${KIT_FILE}.bak"
    {
        printf '\n# Isaac Sim local asset pack (AgiSIM scripts/setup_isaacsim.sh)\n[settings]\n'
        printf 'persistent.isaac.asset_root.default = "%s"\n' "$ISAACSIM_ASSET_ROOT"
        printf 'exts."isaacsim.gui.content_browser".folders = [\n'
        for folder in Robots Robots_Multiphysics People IsaacLab Props Environments Materials Samples Sensors; do
            printf '    "%s/Isaac/%s",\n' "$ISAACSIM_ASSET_ROOT" "$folder"
        done
        printf ']\n'
    } >> "$KIT_FILE"
    echo -e "${C_GREEN}[OK] Asset root:${C_RESET} ${ISAACSIM_ASSET_ROOT}"
fi

# ---------------------------------------------------------
# Step 2: Copy Mid_360.usda LiDAR Sensor Asset
# ---------------------------------------------------------
echo -e "\n${C_CYAN}${C_BOLD}[Step 2/4] Installing Mid-360 LiDAR asset...${C_RESET}"

SRC_MID360="${AGISIM_DIR}/extensions/pegasus.simulator/pegasus/simulator/assets/sensors/lidar/Mid_360.usda"
DEST_DIR="${ISAACSIM_ASSET_ROOT}/Isaac/Sensors/NVIDIA"
DEST_MID360="${DEST_DIR}/Mid_360.usda"

if [ ! -f "$SRC_MID360" ]; then
    echo -e "${C_RED}[ERROR] Source asset not found at: ${SRC_MID360}${C_RESET}"
    exit 1
fi

mkdir -p "$DEST_DIR"
if [ -f "$DEST_MID360" ] && cmp -s "$SRC_MID360" "$DEST_MID360"; then
    echo -e "${C_GREEN}[SKIP] Mid_360.usda already matches:${C_RESET} ${DEST_MID360}"
else
    cp "$SRC_MID360" "$DEST_MID360"
    echo -e "${C_GREEN}[OK] Copied Mid_360.usda to:${C_RESET} ${DEST_MID360}"
fi

# ---------------------------------------------------------
# Step 3: Register Mid_360.usda in RTX LiDAR configs
# ---------------------------------------------------------
echo -e "\n${C_CYAN}${C_BOLD}[Step 3/4] Registering Mid-360 LiDAR in RTX configs...${C_RESET}"

# Isaac Sim 6 keeps the legacy command configuration in extsDeprecated.
# The deprecated API may re-export the experimental registry.
LIDAR_CONFIG_CANDIDATES=(
    "${ISAACSIM_PATH}/exts/isaacsim.sensors.experimental.rtx/isaacsim/sensors/experimental/rtx/impl/rtx_lidar_configs.py"
    "${ISAACSIM_PATH}/exts/isaacsim.sensors.rtx/isaacsim/sensors/rtx/impl/supported_lidar_configs.py"
    "${ISAACSIM_PATH}/extsDeprecated/isaacsim.sensors.rtx/isaacsim/sensors/rtx/impl/supported_lidar_configs.py"
)

CONFIG_FOUND=false
for config_file in "${LIDAR_CONFIG_CANDIDATES[@]}"; do
    if [ ! -f "$config_file" ]; then
        continue
    fi
    registration=$(python3 - "$config_file" << 'PYEOF'
import ast
from pathlib import Path
import shutil
import sys

path = Path(sys.argv[1])
content = path.read_text(encoding="utf-8")
tree = ast.parse(content, filename=str(path))
registry = None
for node in tree.body:
    targets = node.targets if isinstance(node, ast.Assign) else (
        [node.target] if isinstance(node, ast.AnnAssign) else []
    )
    if any(isinstance(target, ast.Name) and target.id == "SUPPORTED_LIDAR_CONFIGS" for target in targets):
        registry = node.value
        break

if registry is None:
    # Isaac Sim 6's deprecated module re-exports the experimental registry.
    for node in tree.body:
        if isinstance(node, ast.ImportFrom) and node.module == "isaacsim.sensors.experimental.rtx":
            if any(alias.name == "SUPPORTED_LIDAR_CONFIGS" and alias.asname in (None, "SUPPORTED_LIDAR_CONFIGS") for alias in node.names):
                print("REEXPORT")
                sys.exit(0)
    sys.exit(f"No supported LiDAR registry definition found in {path}")
if not isinstance(registry, ast.Dict):
    sys.exit(f"Unsupported LiDAR registry format in {path}; file left unchanged")

asset = "/Isaac/Sensors/NVIDIA/Mid_360.usda"
if any(isinstance(key, ast.Constant) and key.value == asset for key in registry.keys):
    print("EXISTS")
    sys.exit(0)

# AST column offsets are UTF-8 byte offsets. Insert just inside the dictionary.
lines = content.encode("utf-8").splitlines(keepends=True)
offset = sum(map(len, lines[:registry.lineno - 1])) + registry.col_offset + 1
entry = f'\n    "{asset}": set(),\n'.encode("utf-8")
updated = (content.encode("utf-8")[:offset] + entry + content.encode("utf-8")[offset:]).decode("utf-8")
compile(updated, str(path), "exec")
backup = Path(str(path) + ".bak")
if not backup.exists():
    shutil.copy2(path, backup)
path.write_text(updated, encoding="utf-8")
print("ADDED")
PYEOF
    )
    case "$registration" in
        REEXPORT)
            echo -e "${C_GREEN}[SKIP] Uses the shared experimental registry:${C_RESET} ${config_file}"
            ;;
        EXISTS|ADDED)
            CONFIG_FOUND=true
            echo -e "${C_GREEN}[OK] Mid_360.usda registered in:${C_RESET} ${config_file} (${registration})"
            ;;
        *)
            echo -e "${C_RED}[ERROR] Unexpected registration result: ${registration}${C_RESET}"
            exit 1
            ;;
    esac
done

if [ "$CONFIG_FOUND" = false ]; then
    echo -e "${C_RED}[ERROR] No writable LiDAR registry definition found in ${ISAACSIM_PATH}.${C_RESET}"
    exit 1
fi

# ---------------------------------------------------------
# Step 4: Install the Pegasus extension into Isaac Sim's Python
# ---------------------------------------------------------
echo -e "\n${C_CYAN}${C_BOLD}[Step 4/4] Installing the Pegasus extension...${C_RESET}"
env -u PYTHONPATH -u LD_LIBRARY_PATH "${ISAACSIM_PATH}/python.sh" -m pip install --quiet --disable-pip-version-check \
    --editable "${AGISIM_DIR}/extensions/pegasus.simulator"

echo -e "\n${C_BOLD}${C_GREEN}✔ AgiSIM is set up in ${ISAACSIM_PATH} ($(cat "${ISAACSIM_PATH}/VERSION")).${C_RESET}"
if ! grep -qs "AgiSIM/scripts/isaac_run.sh\|${SCRIPT_DIR}/isaac_run.sh" "${HOME}/.bashrc"; then
    echo "Add this line to ~/.bashrc for the isaac_run and agisim commands:"
    echo "  source ${SCRIPT_DIR}/isaac_run.sh"
fi
