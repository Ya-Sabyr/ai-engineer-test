PRAGMA foreign_keys = ON;
PRAGMA journal_mode = WAL;

CREATE TABLE IF NOT EXISTS turns (
    id              TEXT PRIMARY KEY,
    user_id         TEXT,
    session_id      TEXT NOT NULL,
    timestamp       TEXT NOT NULL,
    messages_json   TEXT NOT NULL,
    metadata_json   TEXT NOT NULL DEFAULT '{}',
    created_at      TEXT NOT NULL DEFAULT (datetime('now'))
);
CREATE INDEX IF NOT EXISTS idx_turns_user_session ON turns(user_id, session_id, created_at);
CREATE INDEX IF NOT EXISTS idx_turns_session      ON turns(session_id);
CREATE INDEX IF NOT EXISTS idx_turns_user         ON turns(user_id, created_at);

CREATE TABLE IF NOT EXISTS messages (
    id              TEXT PRIMARY KEY,
    turn_id         TEXT NOT NULL REFERENCES turns(id) ON DELETE CASCADE,
    user_id         TEXT,
    session_id      TEXT NOT NULL,
    role            TEXT NOT NULL,
    name            TEXT,
    content         TEXT NOT NULL,
    seq             INTEGER NOT NULL,
    embedding       BLOB,
    created_at      TEXT NOT NULL DEFAULT (datetime('now'))
);
CREATE INDEX IF NOT EXISTS idx_msg_turn    ON messages(turn_id, seq);
CREATE INDEX IF NOT EXISTS idx_msg_user    ON messages(user_id, created_at);
CREATE INDEX IF NOT EXISTS idx_msg_session ON messages(session_id, created_at);

CREATE TABLE IF NOT EXISTS memories (
    id              TEXT PRIMARY KEY,
    user_id         TEXT,
    session_id      TEXT,
    type            TEXT NOT NULL,
    category        TEXT NOT NULL,
    key             TEXT,
    value           TEXT NOT NULL,
    summary         TEXT,
    confidence      REAL NOT NULL DEFAULT 0.7,
    source          TEXT NOT NULL,
    source_session  TEXT,
    source_turn     TEXT REFERENCES turns(id) ON DELETE SET NULL,
    active          INTEGER NOT NULL DEFAULT 1,
    -- ON DELETE SET NULL avoids FK violations when a superseded ancestor is removed; the store relinks chains.
    supersedes      TEXT REFERENCES memories(id) ON DELETE SET NULL,
    embedding       BLOB,
    created_at      TEXT NOT NULL DEFAULT (datetime('now')),
    updated_at      TEXT NOT NULL DEFAULT (datetime('now'))
);
CREATE INDEX IF NOT EXISTS idx_mem_user_active ON memories(user_id, active, category);
CREATE INDEX IF NOT EXISTS idx_mem_user_key    ON memories(user_id, category, key, active);
CREATE INDEX IF NOT EXISTS idx_mem_session     ON memories(session_id);

CREATE VIRTUAL TABLE IF NOT EXISTS messages_fts USING fts5(
    content, content='messages', content_rowid='rowid'
);

CREATE TRIGGER IF NOT EXISTS messages_ai AFTER INSERT ON messages BEGIN
    INSERT INTO messages_fts(rowid, content) VALUES (new.rowid, new.content);
END;
CREATE TRIGGER IF NOT EXISTS messages_ad AFTER DELETE ON messages BEGIN
    INSERT INTO messages_fts(messages_fts, rowid, content) VALUES('delete', old.rowid, old.content);
END;
CREATE TRIGGER IF NOT EXISTS messages_au AFTER UPDATE ON messages BEGIN
    INSERT INTO messages_fts(messages_fts, rowid, content) VALUES('delete', old.rowid, old.content);
    INSERT INTO messages_fts(rowid, content) VALUES (new.rowid, new.content);
END;

-- Drop legacy memories_fts (idempotent on fresh DBs that never had it).
DROP TRIGGER IF EXISTS memories_ai;
DROP TRIGGER IF EXISTS memories_ad;
DROP TRIGGER IF EXISTS memories_au;
DROP TABLE IF EXISTS memories_fts;
