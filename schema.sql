BEGIN;
CREATE TABLE IF NOT EXISTS corpora (
    id TEXT PRIMARY KEY,
    chunk_words INTEGER NOT NULL CHECK(chunk_words > 0),
    overlap_words INTEGER NOT NULL CHECK(overlap_words >= 0 AND overlap_words < chunk_words)
);
CREATE TABLE IF NOT EXISTS sources (
    corpus_id TEXT NOT NULL REFERENCES corpora(id),
    source_key TEXT NOT NULL,
    kind TEXT NOT NULL CHECK(kind IN ('slides','transcript','edstem')),
    title TEXT NOT NULL,
    uri TEXT NOT NULL,
    PRIMARY KEY(corpus_id, source_key)
);
CREATE TABLE IF NOT EXISTS chunks (
    id INTEGER PRIMARY KEY,
    corpus_id TEXT NOT NULL,
    source_key TEXT NOT NULL,
    ordinal INTEGER NOT NULL,
    locator TEXT NOT NULL,
    body TEXT NOT NULL,
    FOREIGN KEY(corpus_id, source_key) REFERENCES sources(corpus_id, source_key),
    UNIQUE(corpus_id, source_key, ordinal)
);
CREATE TABLE IF NOT EXISTS eval_cases (
    dataset_version TEXT NOT NULL,
    case_id TEXT NOT NULL,
    split TEXT NOT NULL CHECK(split IN ('dev','test')),
    question TEXT NOT NULL,
    expected_route TEXT NOT NULL CHECK(expected_route IN ('answer','hint','abstain')),
    reference TEXT NOT NULL,
    evidence_json TEXT NOT NULL,
    PRIMARY KEY(dataset_version, case_id)
);
CREATE TABLE IF NOT EXISTS runs (
    id INTEGER PRIMARY KEY,
    corpus_id TEXT REFERENCES corpora(id),
    dataset_version TEXT NOT NULL,
    split TEXT NOT NULL CHECK(split IN ('dev','test')),
    config_json TEXT NOT NULL,
    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
    UNIQUE(id, dataset_version)
);
CREATE TABLE IF NOT EXISTS results (
    run_id INTEGER NOT NULL,
    dataset_version TEXT NOT NULL,
    case_id TEXT NOT NULL,
    answer TEXT,
    route TEXT,
    hits_json TEXT NOT NULL,
    retrieval_ms REAL CHECK(retrieval_ms >= 0),
    wall_ms REAL CHECK(wall_ms >= 0),
    cpu_ms REAL CHECK(cpu_ms >= 0),
    search_hops INTEGER CHECK(search_hops >= 0),
    cost_usd REAL CHECK(cost_usd >= 0),
    quality REAL CHECK(quality BETWEEN 0 AND 1),
    FOREIGN KEY(run_id, dataset_version) REFERENCES runs(id, dataset_version),
    FOREIGN KEY(dataset_version, case_id) REFERENCES eval_cases(dataset_version, case_id),
    PRIMARY KEY(run_id, case_id)
);
COMMIT;
