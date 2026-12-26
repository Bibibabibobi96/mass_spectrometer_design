"""Small, editable research inputs. No authority, running state or results travel with them."""
from dataclasses import asdict
import json

from ..assemblies.assembly import design_inputs
from ..model_io.model import document, restore
from ..store.codecs.parameters import read_parameters, write_parameters
from .conditions import Study


def condition(drives, study, search=None):
    data = asdict(study)
    if study.analysis:
        from .signals import Detector
        settings = Detector(**study.analysis)
        data["analysis"] = asdict(settings) if settings.mode != "off" else {}
    return dict(drives=document(drives) if drives is not None else None, study=data,
                search=asdict(search) if search is not None else None)


def project(design, conditions, active):
    if active not in conditions or not all(isinstance(k, str) and k.strip() for k in conditions):
        raise ValueError("Name each operating condition and select one")
    return dict(format="msdesign-project/1", design=document(design) if design is not None else None,
                conditions=conditions, active=active)


def inputs(record, name=None):
    if record.get("format") != "msdesign-project/1":
        raise ValueError("Unsupported project format")
    design = restore(record["design"]) if record["design"] else None
    item = record["conditions"][record["active"] if name is None else name]
    drives = restore(item["drives"]) if item["drives"] else None
    if drives is not None:
        design_inputs(design, drives)
    search = None
    if item["search"] is not None:
        from .studies import Search
        search = Search(**item["search"])
    return design, drives, Study(**item["study"]), search


def open_project(path):
    data = read_parameters(path)
    inputs(data)
    return data


def matches(first, second):
    def active(data):
        return json.dumps((data["design"], data["conditions"][data["active"]]), sort_keys=True)
    return active(first) == active(second)


def save_project(path, record):
    for name in record["conditions"]:
        inputs(record, name)
    write_parameters(path, record)
