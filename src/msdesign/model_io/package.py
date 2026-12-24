"""Selective delivery. File IO and byte checks belong to store."""
from ..store.codecs.delivery import archive_bytes, fingerprint, read_archive, unpack_files, write_archive
from ..store.codecs.parameters import read_parameters
from .definitions import Resource
from .model import ModelDirectory, document, open_model, restore


def inspect_model(path):
    """List JSON or ZIP declarations once and select from that exact snapshot."""
    if str(path).lower().endswith(".zip"):
        return ModelDirectory(*read_archive(path))
    return ModelDirectory(read_parameters(path), ())


def pin(path, *, name, revision):
    """Explicit admission of a new external file. Already managed assets supply their known digest."""
    return Resource(name, revision, *fingerprint(path))


def open_reference(resource, path):
    if fingerprint(path) != (resource.size, resource.sha256):
        raise ValueError("Referenced design revision does not match")
    return open_model(path)


def _resources(record):
    found = {}

    def visit(x):
        if type(x) is list:
            for v in x:
                visit(v)
        if type(x) is dict:
            if x.get("type") == "resource":
                r = Resource(**x["data"])
                if found.setdefault(r.name, r) != r:
                    raise ValueError("Conflicting resource revisions")
            elif "array" not in x:
                for v in x.values():
                    visit(v)

    visit(record)
    if len(set(k.casefold() for k in found)) != len(found):
        raise ValueError("Resource filename collision")
    return found


def _delivery(model, files):
    record = document(model)
    resources = _resources(record)
    files = {} if files is None else files
    if not files.keys() <= resources.keys():
        raise ValueError("Unselected attachment")
    return record, {name: (p, resources[name].size, resources[name].sha256) for name, p in files.items()}


def package_bytes(model, *, files=None):
    """Bound archive growth without opening any attachment."""
    return archive_bytes(*_delivery(model, files))


def save_package(path, model, *, files=None):
    """Only referenced and explicitly supplied files travel. Other resources stay external."""
    write_archive(path, *_delivery(model, files))


def open_package(path, *, extract_to=None):
    """Return model and external requirements without touching payloads unless requested."""
    record, entries = read_archive(path)
    model = restore(record)
    resources = _resources(record)
    included = {k: (v.size, v.sha256) for k, v in resources.items() if "files/"+k in entries}
    if len(entries) != len(included):
        raise ValueError("Archive contains unselected attachments")
    if extract_to is not None:
        unpack_files(path, extract_to, included)
    return model, tuple(v for k, v in resources.items() if k not in included)
