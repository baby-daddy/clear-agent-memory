"""Spider uses complete SQL; do not apply WikiSQL's bare-value repair rules."""
import sqlite3

from sqlite_sql.env import SQLiteSqlEnv


class SpiderSQLiteEnv(SQLiteSqlEnv):
    def reset(self, task_index):
        observation = super().reset(task_index)
        self.cnx.execute("PRAGMA query_only = ON")
        self.cnx.set_authorizer(self._read_only)
        return observation

    @staticmethod
    def _read_only(action, first, second, database, trigger):
        if action in (sqlite3.SQLITE_ATTACH, sqlite3.SQLITE_DETACH):
            return sqlite3.SQLITE_DENY
        if action == sqlite3.SQLITE_PRAGMA and first.lower() not in {
            'table_info', 'table_xinfo', 'index_list', 'index_info', 'foreign_key_list'
        }:
            return sqlite3.SQLITE_DENY
        return sqlite3.SQLITE_OK

    def _normalize_gold(self, sql: str) -> str:
        return sql.strip().rstrip(';').strip()

    def _mysql_compatible_sql(self, sql: str) -> str:
        return sql
