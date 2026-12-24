"""Java input shared by offline delivery and a native batch."""


def write_settings(work, settings):
    with (work / "input.properties").open("x", encoding="ascii") as output:
        for key, value in settings.items():
            line = f"{key}={value}"
            if not key or "=" in key or "\n" in line or "\r" in line:
                raise ValueError("Require one COMSOL property per line")
            output.write(line + "\n")
