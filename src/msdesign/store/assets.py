"""试次目录发布后不可原地改写。外部可变输入按内容确认。"""
from hashlib import file_digest
import json
import stat
from pathlib import Path
from .index import read_index, transaction


def fingerprint(path):
    with Path(path).open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def identity(path):
    info = path.stat()
    if not info.st_size or not stat.S_ISREG(info.st_mode) or path.is_symlink():
        raise ValueError(f"受管原件为空或已替换 {path}")
    return [info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns]


def input_reader(identify):
    """Share one check per unchanged external input inside one calculation."""
    seen = {}

    def lookup(path):
        path = Path(path).resolve(strict=True)
        if path not in seen:
            seen[path] = identity(path), identify(path)
        stamp, digest = seen[path]
        if identity(path) != stamp:
            raise ValueError(f"同一计算内输入已变更 {path}")
        return digest

    return lookup


def _products(path, kind):
    names = []
    if kind == "fly":
        names = ["trajectory.csv", "fly_started", "fly_completed"]
        if (path/"config.lua").is_file():
            names.append("config.lua")
            if (path/"run.iob").is_file():
                names.extend(("run.iob", "run.fly2", "run.lua", "terminal.json"))
                names.extend(p.name for p in path.glob("carrier.pa*"))
                if (path/"regions.lua").is_file():
                    names.extend(("regions.lua", "regional.lua"))
                    names.extend(p.name for p in path.glob("region*.pa0"))
    elif kind == "solve":
        names = ["particles.mph" if (path/"particles.mph").is_file() else "plate.mph"]
    elif kind == "prepare":
        if (path/"prepare_config.lua").exists():
            if (path/"field.json").is_file():
                names = ["field.pa0", "field.json", "field.pa#"]
                names.extend(p.name for p in path.glob("field.pa[1-9]*"))
            else:
                names = ["field.pa"]
        else:
            names = [next((n for n in ("geometry.mph", "field.pa") if (path/n).exists()), "geometry.pa#")]
        if names[0] != "geometry.mph":
            surface = Path(names[0]).with_suffix(".pa-surf").name
            if (path/surface).is_file():
                names.append(surface)
    if kind in ("read", "prepare", "solve", "fly"):
        names.extend(n for n in ("input.properties", "plate.csv", "plate-info.csv", "geometry.json",
                                 "particles.csv", "particles-info.csv", "field_samples.csv", "terminal.json")
                     if (path/n).exists())
    return {name: identity(path/name) for name in dict.fromkeys(names)}


def asset(root, ident, *, kind=None):
    return published_asset(root, ident, kind=kind)[0]


def published_asset(root, ident, *, kind=None):
    """Verify one exact attempt and return its path and recorded reconciliation evidence."""
    with read_index(root) as db:
        row = db.execute("SELECT * FROM attempts WHERE id=?", (ident,)).fetchone()
    path = root / ident
    if not row or row["status"] != "published" or not path.is_dir():
        raise FileNotFoundError(ident)
    if kind and kind != row["kind"]:
        raise ValueError("实际动作与所需前置不符")
    if "products" in row.keys() and row["products"]:
        for name, expected in json.loads(row["products"]).items():
            if identity(path/name) != expected:
                raise ValueError(f"{ident} 原始结果已变更 {name}")
    elif row["kind"] in ("solve", "prepare", "fly"):
        # 旧批没有发布身份时，只能按原有内容凭据核验，不能给当前文件补签。
        if not row["product_sha"]:
            raise ValueError(f"{ident} 旧代未绑定，先核实原件")
        primary = next(iter(_products(path, row["kind"])))
        if fingerprint(path/primary) != row["product_sha"]:
            raise ValueError(f"{ident} 原始结果已变更")
        if row["kind"] == "fly":
            for tag in ("started", "completed"):
                if (path/("fly_"+tag)).read_bytes() != (tag+"\n").encode():
                    raise ValueError(f"{ident} Fly {tag} 标记不符")
    return path, row["evidence"]


def publish(root, ident):
    with transaction(root) as db:
        row = db.execute("SELECT status,kind FROM attempts WHERE id=?", (ident,)).fetchone()
        if not row or row["status"] != "finished":
            raise ValueError("缺少完成证据")
        path = root / ident
        work = root / ("tmp-"+ident)
        try:
            products = _products(work if work.exists() else path, row["kind"])
        except (OSError, ValueError) as exc:
            # Keep the actual charge and failed workspace without blocking unrelated work.
            db.execute("UPDATE attempts SET status='failed' WHERE id=?", (ident,))
            failure = exc
        else:
            if work.exists():
                if path.exists():
                    raise FileExistsError(path)
                work.rename(path)
            db.execute("UPDATE attempts SET status='published',products=? WHERE id=?",
                       (json.dumps(products), ident))
            return path
    raise failure


def preview_copies(root, attempts, *, cache_bytes=None, added_bytes=0, limit_bytes=None, target_bytes=None):
    """只读列举指定试次内的工作副本。没有引用证明的一律保护。"""
    root = Path(root).resolve()
    entries = []
    with read_index(root) as db:
        for ident in attempts:
            row = db.execute("SELECT kind,status FROM attempts WHERE id=?", (ident,)).fetchone()
            if row is None:
                entries.append((ident, 0, "未知试次，保护"))
                continue
            kind, status = row
            work = root / (ident if status == "published" else "tmp-"+ident)
            if status != "published" or work.resolve().parent != root:
                entries.append((ident, 0, "未发布或归属不明，保护"))
                continue
            paths = [work/"input.mph"]
            if kind == "fly":
                paths = [*work.glob("carrier.pa*"), *work.glob("region*.pa0"), *work.glob("carrier/carrier.pa*")]
            for path in paths:
                if not path.is_file() or path.resolve() != path:
                    continue
                reason = "受保护，未证明可独立恢复"
                if kind == "read" and (work/"input.properties").exists():
                    settings = (work/"input.properties").read_text(encoding="ascii")
                    if "input_identity=managed:" in settings:
                        reason = "重开副本候选，清理前仍需确认原件、占用及引用"
                entries.append((str(path), path.stat().st_size, reason))
    excess = 0
    if limit_bytes is not None:
        if cache_bytes is None or target_bytes is None or not (0 <= target_bytes < limit_bytes) or min(cache_bytes, added_bytes) < 0:
            raise ValueError("需给出缓存用量、增量和低于上限的回落目标")
        if cache_bytes + added_bytes > limit_bytes:
            excess = cache_bytes + added_bytes - target_bytes
    return {"copies": entries, "soft_shortfall_bytes": excess}
