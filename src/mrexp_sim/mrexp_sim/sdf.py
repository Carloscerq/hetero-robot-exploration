"""Small SDF-writing helpers: inertia, shapes, and the Harmonic plugin names."""

from __future__ import annotations

from xml.sax.saxutils import escape

#: gz-sim 8 (Harmonic) system plugin filenames. These moved between Citadel,
#: Fortress and Harmonic; these are the Harmonic spellings.
PHYSICS = "gz-sim-physics-system"
USER_COMMANDS = "gz-sim-user-commands-system"
SCENE_BROADCASTER = "gz-sim-scene-broadcaster-system"
SENSORS = "gz-sim-sensors-system"
IMU = "gz-sim-imu-system"
CONTACT = "gz-sim-contact-system"
DIFF_DRIVE = "gz-sim-diff-drive-system"
JOINT_STATE_PUBLISHER = "gz-sim-joint-state-publisher-system"
POSE_PUBLISHER = "gz-sim-pose-publisher-system"
LINEAR_BATTERY = "gz-sim-linearbatteryplugin-system"
#: This project's own system (src/mrexp_gz), found via GZ_SIM_SYSTEM_PLUGIN_PATH.
ENERGY_METER = "mrexp-energy-meter-system"


def esc(text: str) -> str:
    return escape(str(text))


def fmt(value: float) -> str:
    """Format a float tersely (9 significant digits)."""
    return f"{float(value):.9g}"


def vec(*values: float) -> str:
    return " ".join(fmt(v) for v in values)


def pose(x: float = 0.0, y: float = 0.0, z: float = 0.0, roll: float = 0.0,
         pitch: float = 0.0, yaw: float = 0.0) -> str:
    return f"<pose>{vec(x, y, z, roll, pitch, yaw)}</pose>"


def box_inertia(mass: float, lx: float, ly: float, lz: float) -> str:
    ixx = mass * (ly * ly + lz * lz) / 12.0
    iyy = mass * (lx * lx + lz * lz) / 12.0
    izz = mass * (lx * lx + ly * ly) / 12.0
    return _inertial(mass, ixx, iyy, izz)


def cylinder_inertia(mass: float, radius: float, length: float) -> str:
    """Inertia of a wheel spinning about its own axis (y, after the roll)."""
    iyy = 0.5 * mass * radius * radius
    ixx = izz = mass * (3.0 * radius * radius + length * length) / 12.0
    return _inertial(mass, ixx, iyy, izz)


def _inertial(mass: float, ixx: float, iyy: float, izz: float) -> str:
    return (
        "<inertial>"
        f"<mass>{fmt(mass)}</mass>"
        "<inertia>"
        f"<ixx>{fmt(ixx)}</ixx><ixy>0</ixy><ixz>0</ixz>"
        f"<iyy>{fmt(iyy)}</iyy><iyz>0</iyz>"
        f"<izz>{fmt(izz)}</izz>"
        "</inertia>"
        "</inertial>"
    )


def material(color: tuple[float, float, float, float]) -> str:
    r, g, b, a = color
    return (
        "<material>"
        f"<ambient>{vec(r * 0.5, g * 0.5, b * 0.5, a)}</ambient>"
        f"<diffuse>{vec(r, g, b, a)}</diffuse>"
        f"<specular>{vec(0.1, 0.1, 0.1, a)}</specular>"
        "</material>"
    )


def box_geometry(lx: float, ly: float, lz: float) -> str:
    return f"<geometry><box><size>{vec(lx, ly, lz)}</size></box></geometry>"


def cylinder_geometry(radius: float, length: float) -> str:
    return (
        "<geometry><cylinder>"
        f"<radius>{fmt(radius)}</radius><length>{fmt(length)}</length>"
        "</cylinder></geometry>"
    )


def sphere_geometry(radius: float) -> str:
    return f"<geometry><sphere><radius>{fmt(radius)}</radius></sphere></geometry>"


def friction(
    mu: float,
    mu2: float | None = None,
    fdir1: str | None = None,
    fdir1_frame: str | None = None,
) -> str:
    """An ODE friction block, optionally with a declared friction direction.

    ``mu`` is along ``fdir1`` and ``mu2`` perpendicular to it. ``fdir1`` is in
    the collision frame unless ``fdir1_frame`` names another (e.g. ``"__model__"``).
    """
    attr = f" gz:expressed_in='{fdir1_frame}'" if fdir1 and fdir1_frame else ""
    direction = f"<fdir1{attr}>{fdir1}</fdir1>" if fdir1 else ""
    return (
        "<surface><friction><ode>"
        f"<mu>{fmt(mu)}</mu><mu2>{fmt(mu2 if mu2 is not None else mu)}</mu2>"
        f"{direction}"
        "</ode></friction></surface>"
    )


def indent(xml: str, levels: int = 1, width: int = 2) -> str:
    """Indent an already-formatted block. Cosmetic: the SDF is read by humans too."""
    pad = " " * (levels * width)
    return "\n".join(pad + line if line.strip() else line for line in xml.splitlines())


def pretty(xml: str) -> str:
    """Re-indent a flat SDF string for readability (a formatter, not a parser)."""
    out: list[str] = []
    depth = 0
    token = ""
    i = 0
    while i < len(xml):
        ch = xml[i]
        if ch == "<":
            if token.strip():
                out.append("  " * depth + token.strip())
            token = ""
            close = xml.startswith("</", i)
            comment = xml.startswith("<!--", i)
            end = xml.find("-->", i) + 2 if comment else xml.find(">", i)
            if end < 2:
                break
            tag = xml[i : end + 1]
            self_closing = tag.endswith("/>") or tag.startswith("<?") or comment
            # <tag>text</tag> on one line
            nxt = xml.find("<", end + 1)
            inline = (
                not close
                and not self_closing
                and nxt != -1
                and xml.startswith("</", nxt)
                and "\n" not in xml[end + 1 : nxt]
            )
            if close:
                depth = max(depth - 1, 0)
                out.append("  " * depth + tag)
            elif inline:
                close_end = xml.find(">", nxt)
                out.append("  " * depth + xml[i : close_end + 1])
                i = close_end + 1
                continue
            else:
                out.append("  " * depth + tag)
                if not self_closing:
                    depth += 1
            i = end + 1
        else:
            token += ch
            i += 1
    return "\n".join(line for line in out if line.strip()) + "\n"
