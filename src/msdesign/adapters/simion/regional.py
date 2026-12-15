"""各局部窗按输入优先级选取，最后一项须为父域。"""
from . import _resource, _write, _wire

def stage_regions(work, regions):
    if not regions or "box" in regions[-1]:
        raise ValueError("缺少父域")
    for r in regions:
        if not r["path"].is_file():
            raise FileNotFoundError(r["path"])
        if "volts" in r and not r["boundary"].is_file():
            raise FileNotFoundError(r["boundary"])
    _resource(work, "regional.lua")
    _write(work/"regions.lua","return "+_wire(regions)+"\n")
