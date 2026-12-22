"""Java input shared by offline delivery and a native batch."""


def write_settings(work, settings):
    with (work / "input.properties").open("x", encoding="ascii") as output:
        output.writelines(f"{key}={value}\n" for key, value in settings.items())
