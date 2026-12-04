"""Prepare official Spider databases for the local SQLite evaluation adapter."""
import argparse
import hashlib
import json
import re
import sqlite3
import tempfile
from pathlib import Path

from tools.dump import split_statements, normalize_create, normalize_mysql_escapes
from tools.spider_sqlite_env import SpiderSQLiteEnv

ROOT = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', type=Path, required=True)
    parser.add_argument('--dump', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    manifest = json.loads((ROOT / 'configs' / 'spider_200_seed42.json').read_text())
    for path, key in [(args.dataset, 'dataset_sha256'), (args.dump, 'dump_sha256')]:
        if hashlib.sha256(path.read_bytes()).hexdigest() != manifest[key]:
            raise ValueError(f'{path.name} differs from the fixed InterCode data release')
    out = args.output
    data_path, dump_path = args.dataset, args.dump
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists():
        raise FileExistsError(f'Choose a new output directory: {out}')
    with tempfile.TemporaryDirectory(dir=out.parent) as stage:
        db_dir = Path(stage) / 'databases'
        db_dir.mkdir()
        build(data_path, dump_path, db_dir, manifest['task_indices'])
        db_dir.rename(out)


def build(data_path, dump_path, out, indices):
    data = json.loads(data_path.read_text(encoding='utf-8'))
    assert len(data) == 1034
    text = dump_path.read_text(encoding='utf-8-sig')
    text = re.sub(r'(?m)^\s*--[^\n]*', '', text)
    text = re.sub(r'/\*!.*?\*/', '', text, flags=re.S)
    db = None
    con = None
    built = []
    try:
        for stmt in split_statements(text):
            upper = stmt.lstrip().upper()
            if upper.startswith('USE '):
                if con:
                    con.commit()
                    con.close()
                db = stmt.split('`')[1]
                dest = out / (db + '.sqlite')
                if dest.exists():
                    raise FileExistsError(dest)
                con = sqlite3.connect(dest)
                con.execute('PRAGMA foreign_keys=OFF')
                built.append(db)
            elif upper.startswith('CREATE TABLE'):
                converted = normalize_create(stmt)
                converted = re.sub(r'(?m)^\s*(?:UNIQUE\s+)?KEY\s+[^\n]+\n?', '', converted)
                converted = re.sub(r'(`[^`]+`)\(\d+\)', r'\1', converted)
                converted = re.sub(r',\s*\)', ')', converted)
                converted = re.sub(r'(?i)\b(TEXT|VARCHAR\(\d+\)|CHAR\(\d+\))', r'\1 COLLATE NOCASE', converted)
                con.execute(converted)
            elif upper.startswith('INSERT INTO'):
                con.execute(normalize_mysql_escapes(stmt))
            elif upper.startswith('DROP TABLE'):
                con.execute(stmt)
            elif upper.startswith(('CREATE USER', 'GRANT ', 'FLUSH ', 'CREATE DATABASE', 'LOCK ', 'UNLOCK ', 'SET ')) or not stmt.strip():
                continue
            else:
                raise ValueError('Unhandled dump statement: ' + stmt[:140])
        if con:
            con.commit()
    finally:
        if con:
            con.close()
    assert set(built) == {r['db'] for r in data}
    env = SpiderSQLiteEnv(data_path=data_path, sqlite_root=out, work_root=None)
    checks = []
    try:
        for index in indices:
            env.reset(index)
            rows = env._execute(env._normalize_gold(env.gold))
            assert isinstance(rows, list)
            checks.append({'task_id': index, 'db': env.current_db, 'gold_rows': len(rows)})
    finally:
        env.close()
    print(f'Prepared {len(built)} databases and executed all {len(checks)} selected gold queries.')

if __name__ == '__main__':
    main()
