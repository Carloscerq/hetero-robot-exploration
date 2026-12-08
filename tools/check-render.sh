#!/usr/bin/env bash
#
# check-render -- is the container's rendering real?
#
# Confirm hardware rendering inside the container before anything else. The
# Velodyne on the vendor Husky is a rendering-based gpu_lidar, so a fall back to
# llvmpipe does not merely slow the GUI down -- it collapses lidar throughput,
# and with it the real-time factor every latency measurement is taken against.
# Software rendering never announces itself, so this script makes it.
#
# Installed in the image as /usr/local/bin/check-render. Run it first in a fresh
# container, before any profiling:
#
#     ./tools/dev.sh check-render
#
# Exit status: 0 if rendering is hardware-backed, 1 if anything is wrong, so it
# can gate a CI job or a bringup script.
#
set -uo pipefail
status=0

echo "== /dev/dri =="
if [ -d /dev/dri ]; then
    ls -l /dev/dri
    if [ -z "$(find /dev/dri -maxdepth 1 -name 'render*' -readable -writable)" ]; then
        echo "FAIL: /dev/dri present but not writable by $(id -un) (groups: $(id -Gn))"
        echo "      the host's render/video GIDs differ from the image's --"
        echo "      add group_add in compose, or --group-add on docker run"
        status=1
    fi
else
    echo "FAIL: /dev/dri is not mounted -- pass --device /dev/dri"
    status=1
fi

# A renderer dump is not one verdict. `eglinfo -B` reports one block per EGL
# platform, and on a working NVIDIA container Mesa's software ICD is *also*
# enumerated as an extra "Platform Device" -- so a single grep over every
# renderer line in the file sees llvmpipe and condemns a perfectly good GPU.
# That is a false negative with teeth: it makes the §0.1 gate unpassable, and a
# real fallback to software looks exactly the same as this. So: parse per
# platform, and judge only the platforms Gazebo actually renders on.
SOFTWARE_RE='llvmpipe|softpipe|swrast'

# Platforms that matter per path. Headless sensor rendering (`gz sim -s`, which
# is how every §8 experiment runs) goes through EGL on GBM / surfaceless / an
# EGL device; the GUI goes through GLX.
EGL_REQUIRED='gbm|surfaceless|device'
GLX_REQUIRED='default'

pairs() {  # pairs <dump>; prints "<platform>\t<renderer>" for every renderer line
    awk '
      /^[A-Za-z].*platform:[[:space:]]*$/ {
          sub(/[[:space:]]*platform:[[:space:]]*$/, ""); plat = $0; next
      }
      tolower($0) ~ /renderer/ {
          value = $0
          sub(/^[^:]*:[[:space:]]*/, "", value)
          # "Extended renderer info (GLX_MESA_query_renderer):" has the word but
          # no value -- it is a heading, not a renderer.
          if (value != "" && value != $0)
              printf "%s\t%s\n", (plat == "" ? "default" : plat), value
      }
    ' <<<"$1"
}

probe() {  # probe <tool> <label> <required-platform-regex>
    local tool="$1" label="$2" required="$3" out parsed
    if ! command -v "$tool" >/dev/null; then
        # Not a skip: the image installs mesa-utils precisely so this probe can
        # run, so a missing tool means the check is vacuous rather than passed.
        echo "FAIL: ${tool} is not installed -- cannot verify the ${label} path"
        status=1
        return 0
    fi
    out="$("$tool" -B 2>&1)" || out="$("$tool" 2>&1)"
    parsed="$(pairs "$out")"

    if [ -z "$parsed" ]; then
        # No renderer line at all means no context was created: vacuous, not passed.
        echo "FAIL: ${label} created no context -- renderer unknown"
        # Never `echo "$out" | grep -q`: under pipefail, grep -q exits on the
        # first match, echo takes SIGPIPE, the pipeline returns 141, and the
        # caller reads a match as a miss -- which once let llvmpipe pass as "OK".
        # Here-strings have no upstream process to kill.
        grep -iE 'error|unable|invalid' <<<"$out" | head -n 3 | sed 's/^/      /'
        status=1
        return 0
    fi

    # A platform is judged by the best device on it, not by every device on it.
    # One platform can enumerate several EGL devices -- on this host "Platform
    # Device" lists both the RTX 4060 and Mesa's software device -- and a
    # platform that can reach the GPU is hardware-backed even though a software
    # device sits next to it. Only a platform with *no* hardware device is a
    # real fallback.
    local plat renderer verdict key
    local hw_plats="" sw_plats="" seen=""
    while IFS=$'\t' read -r plat renderer; do
        [ -n "$plat" ] || continue
        key="$(tr 'A-Z' 'a-z' <<<"$plat")"
        if grep -qiE "$SOFTWARE_RE" <<<"$renderer"; then
            verdict="SOFTWARE"
            grep -qxF "$key" <<<"$sw_plats" || sw_plats="${sw_plats}${key}"$'\n'
        else
            verdict="hardware"
            grep -qxF "$key" <<<"$hw_plats" || hw_plats="${hw_plats}${key}"$'\n'
        fi
        # One line per platform+verdict, not per GL profile: eglinfo repeats the
        # same renderer for core / compat / ES.
        if ! grep -qxF "${key}|${verdict}" <<<"$seen"; then
            seen="${seen}${key}|${verdict}"$'\n'
            printf '  %-26s %-9s %s\n' "$plat" "$verdict" "$renderer"
        fi
    done <<<"$parsed"

    local -a required_hw=() required_sw=() other_sw=()
    while read -r key; do
        [ -n "$key" ] || continue
        if grep -qiE "$required" <<<"$key"; then
            if grep -qxF "$key" <<<"$hw_plats"; then
                required_hw+=("$key")
            else
                required_sw+=("$key")
            fi
        elif ! grep -qxF "$key" <<<"$hw_plats"; then
            other_sw+=("$key")
        fi
    done <<<"$(printf '%s%s' "$hw_plats" "$sw_plats" | sort -u)"

    if [ "${#required_hw[@]}" -eq 0 ]; then
        echo "FAIL: ${label} has no hardware renderer on the path that matters"
        echo "      (looked for a platform matching /${required}/ backed by a GPU)"
        status=1
    elif [ "${#required_sw[@]}" -gt 0 ]; then
        # A platform Gazebo may pick can only do software: a sensor could be
        # rendered in software depending on which one ogre2 lands on.
        echo "FAIL: ${label} can only do software on: ${required_sw[*]}"
        status=1
    else
        echo "  -> ${label} hardware-backed on: ${required_hw[*]}"
        if grep -q . <<<"$sw_plats"; then
            echo "     (a software device is enumerated alongside the GPU -- normal,"
            echo "      and not a fallback: every platform above reaches the GPU)"
        fi
        if [ "${#other_sw[@]}" -gt 0 ]; then
            echo "     (software-only platforms, unused by gz: ${other_sw[*]})"
        fi
    fi
}

echo
echo "== EGL (headless sensor rendering path, gz sim -s) =="
probe eglinfo EGL "$EGL_REQUIRED"

echo
echo "== GLX (GUI path; needs DISPLAY) =="
if [ -n "${DISPLAY:-}" ]; then
    probe glxinfo GLX "$GLX_REQUIRED"
else
    echo "(DISPLAY unset -- skipped; expected for headless runs)"
fi

echo
if [ "$status" -eq 0 ]; then
    echo "OK: hardware rendering available"
else
    echo "NOT OK: fix this before trusting any timing measurement"
fi
exit "$status"
