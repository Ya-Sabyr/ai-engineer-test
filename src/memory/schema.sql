-- Memory service schema.  Idempotent (CREATE ... IF NOT EXISTS).
-- Runs on lifespan startup via store.py:_apply_schema.

PRAGMA foreign_keys = ON;
PRAGMA journal_mode = WAL;

-- Raw turns. One row per POST /turns. The list of messages is denormalised in
-- messages_json AND flattened into the messages table below; both are kept so
-- /turns can reconstruct the original payload while FTS / embeddings see one
-- row per message.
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

-- Flattened messages. Used for FTS, per-message embeddings, snippet citations.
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

-- Structured memories.  /users/{user_id}/memories maps to this 1:1.
CREATE TABLE IF NOT EXISTS memories (
    id              TEXT PRIMARY KEY,
    user_id         TEXT,
    session_id      TEXT,
    type            TEXT NOT NULL,         -- fact | preference | opinion | event
    category        TEXT NOT NULL,         -- employment | location | pet | dietary | ...
    key             TEXT,                  -- e.g. current_company; NULL for free-form
    value           TEXT NOT NULL,
    summary         TEXT,                  -- one-line render for context block
    confidence      REAL NOT NULL DEFAULT 0.7,
    source          TEXT NOT NULL,         -- user_explicit | inferred_rule | inferred_llm
    source_session  TEXT,
    source_turn     TEXT REFERENCES turns(id) ON DELETE SET NULL,
    active          INTEGER NOT NULL DEFAULT 1,
    -- ON DELETE SET NULL so deleting a superseded ancestor doesn't cascade
    -- into a FK violation on the active row that points at it. Chain repair
    -- (re-promoting the prior memory to active) is handled in the store.
    supersedes      TEXT REFERENCES memories(id) ON DELETE SET NULL,
    embedding       BLOB,
    created_at      TEXT NOT NULL DEFAULT (datetime('now')),
    updated_at      TEXT NOT NULL DEFAULT (datetime('now'))
);
CREATE INDEX IF NOT EXISTS idx_mem_user_active ON memories(user_id, active, category);
CREATE INDEX IF NOT EXISTS idx_mem_user_key    ON memories(user_id, category, key, active);
CREATE INDEX IF NOT EXISTS idx_mem_session     ON memories(session_id);

-- FTS5 shadow tables (BM25). Triggers keep them in sync.
CREATE VIRTUAL TABLE IF NOT EXISTS messages_fts USING fts5(
    content, content='messages', content_rowid='rowid'
);
CREATE VIRTUAL TABLE IF NOT EXISTS memories_fts USING fts5(
    value, summary, category, content='memories', content_rowid='rowid'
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

CREATE TRIGGER IF NOT EXISTS memories_ai AFTER INSERT ON memories BEGIN
    INSERT INTO memories_fts(rowid, value, summary, category) VALUES (new.rowid, new.value, new.summary, new.category);
END;
CREATE TRIGGER IF NOT EXISTS memories_ad AFTER DELETE ON memories BEGIN
    INSERT INTO memories_fts(memories_fts, rowid, value, summary, category) VALUES('delete', old.rowid, old.value, old.summary, old.category);
END;
CREATE TRIGGER IF NOT EXISTS memories_au AFTER UPDATE ON memories BEGIN
    INSERT INTO memories_fts(memories_fts, rowid, value, summary, category) VALUES('delete', old.rowid, old.value, old.summary, old.category);
    INSERT INTO memories_fts(rowid, value, summary, category) VALUES (new.rowid, new.value, new.summary, new.category);
END;
