"""代次就是产生该原生资产的试次。显式读取不搜索其他目录。"""
from .index import transaction

def asset(root, ident):
    with transaction(root) as db:
        row = db.execute("SELECT status FROM attempts WHERE id=?", (ident,)).fetchone()
    path = root / ident
    if not row or row[0] != "published" or not path.is_dir():
        raise FileNotFoundError(ident)
    return path

def publish(root, ident):
    with transaction(root) as db:
        row = db.execute("SELECT status FROM attempts WHERE id=?", (ident,)).fetchone()
        if not row or row[0] != 'finished':
            raise ValueError("缺少完成证据")
        path = root / ident
        if not path.exists():
            (root / ("tmp-"+ident)).rename(path)
        db.execute("UPDATE attempts SET status='published' WHERE id=?", (ident,))
    return path
