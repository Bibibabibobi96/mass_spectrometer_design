"""代次就是产生该原生资产的试次。显式读取不搜索其他目录。"""
from functools import lru_cache
from hashlib import file_digest
from pathlib import Path
import stat
from .index import transaction


def _hash(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


@lru_cache(maxsize=256)
def _frozen(path, inode, size, modified, changed):
    return _hash(path)


def fingerprint(path):
    """只为只读快照按文件身份缓存。可写输入按本次实际内容核实。"""
    path = Path(path).resolve()
    info = path.stat()
    if not info.st_mode & stat.S_IWRITE:
        return _frozen(path,info.st_ino,info.st_size,info.st_mtime_ns,info.st_ctime_ns)
    return _hash(path)


def _product(path, kind):
    if kind=="fly":
        for tag in ("started","completed"):
            if (path/("fly_"+tag)).read_bytes() != (tag+"\n").encode():
                raise ValueError(f"{path.name} Fly {tag} 标记不符")
        file = path/"trajectory.csv"
    elif kind=="prepare" and (path/"geometry.mph").is_file():
        file = path/"geometry.mph"
    elif kind=="prepare":
        file = path/"field.pa" if (path/"field.pa").exists() else path/"geometry.pa#"
    else:
        return None
    if not file.stat().st_size:
        raise ValueError(f"{file} 为空")
    return fingerprint(file)


def asset(root, ident, *, kind=None):
    with transaction(root) as db:
        row = db.execute("SELECT status,kind,product_sha FROM attempts WHERE id=?", (ident,)).fetchone()
    path = root / ident
    if not row or row[0] != "published" or not path.is_dir():
        raise FileNotFoundError(ident)
    if kind and kind!=row["kind"]:
        raise ValueError("实际动作与所需前置不符")
    if _product(path,row["kind"])!=row["product_sha"]:
        raise ValueError(f"{ident} 原始结果已变更或旧代未绑定，先核实原件")
    return path


def publish(root, ident):
    with transaction(root) as db:
        row = db.execute("SELECT status,kind,product_sha FROM attempts WHERE id=?", (ident,)).fetchone()
        if not row or row[0] != 'finished':
            raise ValueError("缺少完成证据")
    path = root / ident
    product = _product(path if path.exists() else root/("tmp-"+ident),row["kind"])
    with transaction(root) as db:
        if not path.exists():
            (root / ("tmp-"+ident)).rename(path)
        db.execute("UPDATE attempts SET status='published',product_sha=? WHERE id=? AND status='finished'", (product,ident))
    return path
