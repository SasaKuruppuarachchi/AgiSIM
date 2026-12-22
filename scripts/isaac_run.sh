# Source from ~/.bashrc:  source ~/AgiSIM/scripts/isaac_run.sh
#   isaac_run                  Isaac Sim window
#   isaac_run script.py ...    run a script with Isaac Sim's Python
#   isaac_run --option ...     Isaac Sim with command line options
# Uses AgiSIM's Isaac Sim (scripts/isaacsim_release.sh) and its bundled ROS 2 libraries, in a subshell: the calling
# shell keeps its own ROS environment and ISAACSIM_PATH.
_AGISIM_SCRIPTS="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
isaac_run() (
    source "${_AGISIM_SCRIPTS}/isaacsim_release.sh"
    ISAACSIM_PATH="$(agisim_isaacsim_path)"; export ISAACSIM_PATH
    if [[ ! -x "${ISAACSIM_PATH}/python.sh" ]]; then
        echo "Isaac Sim not found: ${ISAACSIM_PATH} (run scripts/install_isaacsim.sh)" >&2; exit 1
    fi
    source "${_AGISIM_SCRIPTS}/isaac_ros_env.sh" || exit 1
    if [[ $# -gt 0 && "$1" != --* ]]; then
        [[ -f "$1" ]] || { echo "File not found: $1" >&2; exit 1; }
        exec "${ISAACSIM_PATH}/python.sh" "$@"
    fi
    exec "${ISAACSIM_PATH}/isaac-sim.sh" "$@"
)
alias agisim="${_AGISIM_SCRIPTS}/run_sim.sh"
