import fs from "node:fs";
import path from "node:path";
import Database from "better-sqlite3";
import {
  WorldStateSchema,
  type WorldState,
} from "./schema.js";

/**
 * SQLite-backed world model store.
 *
 * The store owns the only mutable copy of the world. Every write is a
 * transaction that bumps a revision and appends an immutable transition row,
 * so the full State -> Decision -> Action -> State history is auditable.
 *
 * Use `:memory:` for tests or ephemeral runs.
 */

export interface WorldSnapshot {
  state: WorldState;
  revision: number;
}

export interface StateTransition {
  id: number;
  tick: number;
  action: string;
  reason: string;
  before: WorldState;
  after: WorldState;
  createdAt: string;
}

export interface DecisionRunRecord {
  id: number;
  tick: number;
  stateRevision: number;
  trajectory: unknown;
  finalAction: string | null;
  createdAt: string;
}

export interface ActionRecord {
  id: number;
  tick: number;
  action: string;
  mode: string;
  reason: string;
  detail: string | null;
  createdAt: string;
}

interface WorldStateRow {
  revision: number;
  state: string;
}

interface TransitionRow {
  id: number;
  tick: number;
  action: string;
  reason: string;
  before_state: string;
  after_state: string;
  created_at: string;
}

interface DecisionRow {
  id: number;
  tick: number;
  state_revision: number;
  trajectory: string;
  final_action: string | null;
  created_at: string;
}

interface ActionRow {
  id: number;
  tick: number;
  action: string;
  mode: string;
  reason: string;
  detail: string | null;
  created_at: string;
}

export interface SetStateOptions {
  tick: number;
  action: string;
  reason: string;
  /** Optimistic concurrency check. Omit for single-writer loops. */
  expectedRevision?: number;
}

export interface WorldModelStoreOptions {
  now?: () => Date;
}

export class WorldModelStore {
  private readonly db: Database.Database;
  private readonly now: () => Date;
  private closed = false;

  constructor(databasePath: string, options: WorldModelStoreOptions = {}) {
    this.now = options.now ?? (() => new Date());

    if (databasePath !== ":memory:") {
      const absolute = path.resolve(databasePath);
      fs.mkdirSync(path.dirname(absolute), { recursive: true });
      this.db = new Database(absolute);
      this.db.pragma("journal_mode = WAL");
    } else {
      this.db = new Database(":memory:");
    }

    this.db.pragma("foreign_keys = ON");
    this.db.pragma("busy_timeout = 5000");
    this.migrate();
  }

  private migrate(): void {
    this.db.exec(`
      CREATE TABLE IF NOT EXISTS world_state (
        id         INTEGER PRIMARY KEY CHECK (id = 1),
        revision   INTEGER NOT NULL,
        state      TEXT NOT NULL,
        updated_at TEXT NOT NULL
      );

      CREATE TABLE IF NOT EXISTS transitions (
        id           INTEGER PRIMARY KEY AUTOINCREMENT,
        tick         INTEGER NOT NULL,
        action       TEXT NOT NULL,
        reason       TEXT NOT NULL,
        before_state TEXT NOT NULL,
        after_state  TEXT NOT NULL,
        created_at   TEXT NOT NULL
      );

      CREATE TABLE IF NOT EXISTS decision_runs (
        id             INTEGER PRIMARY KEY AUTOINCREMENT,
        tick           INTEGER NOT NULL,
        state_revision INTEGER NOT NULL,
        trajectory     TEXT NOT NULL,
        final_action   TEXT,
        created_at     TEXT NOT NULL
      );

      CREATE TABLE IF NOT EXISTS actions (
        id         INTEGER PRIMARY KEY AUTOINCREMENT,
        tick       INTEGER NOT NULL,
        action     TEXT NOT NULL,
        mode       TEXT NOT NULL,
        reason     TEXT NOT NULL,
        detail     TEXT,
        created_at TEXT NOT NULL
      );

      CREATE INDEX IF NOT EXISTS idx_transitions_tick ON transitions (tick);
      CREATE INDEX IF NOT EXISTS idx_actions_tick ON actions (tick);
      CREATE INDEX IF NOT EXISTS idx_actions_action ON actions (action, tick);
    `);
  }

  /** Seeds the world once. Existing state is never overwritten. */
  initialize(state: WorldState): WorldSnapshot {
    const validated = WorldStateSchema.parse(state);
    this.db
      .prepare(
        `INSERT OR IGNORE INTO world_state (id, revision, state, updated_at)
         VALUES (1, 1, ?, ?)`,
      )
      .run(JSON.stringify(validated), validated.updatedAt);
    return this.getSnapshot();
  }

  /** Deletes all history and installs a fresh world. Used by `--reset`. */
  reset(state: WorldState): WorldSnapshot {
    const validated = WorldStateSchema.parse(state);
    const tx = this.db.transaction(() => {
      this.db.exec(
        "DELETE FROM actions; DELETE FROM decision_runs; DELETE FROM transitions; DELETE FROM world_state;",
      );
      this.db
        .prepare(
          `INSERT INTO world_state (id, revision, state, updated_at)
           VALUES (1, 1, ?, ?)`,
        )
        .run(JSON.stringify(validated), validated.updatedAt);
    });
    tx();
    return this.getSnapshot();
  }

  getSnapshot(): WorldSnapshot {
    const row = this.db
      .prepare("SELECT revision, state FROM world_state WHERE id = 1")
      .get() as WorldStateRow | undefined;

    if (!row) {
      throw new Error("World model is not initialized. Call initialize() first.");
    }

    return {
      revision: row.revision,
      state: this.parseState(row.state),
    };
  }

  getState(): WorldState {
    return this.getSnapshot().state;
  }

  getRevision(): number {
    return this.getSnapshot().revision;
  }

  /**
   * Validates and persists the next state, appends a transition, and returns
   * the new revision. The write is atomic.
   */
  setState(next: WorldState, options: SetStateOptions): WorldSnapshot {
    const validated = WorldStateSchema.parse(next);

    const tx = this.db.transaction((): number => {
      const current = this.db
        .prepare("SELECT revision, state FROM world_state WHERE id = 1")
        .get() as WorldStateRow | undefined;

      if (!current) {
        throw new Error("World model is not initialized. Call initialize() first.");
      }

      if (
        options.expectedRevision !== undefined &&
        current.revision !== options.expectedRevision
      ) {
        throw new Error(
          `Optimistic concurrency conflict: expected revision ${options.expectedRevision}, found ${current.revision}.`,
        );
      }

      const revision = current.revision + 1;
      const createdAt = this.now().toISOString();

      this.db
        .prepare("UPDATE world_state SET revision = ?, state = ?, updated_at = ? WHERE id = 1")
        .run(revision, JSON.stringify(validated), validated.updatedAt);

      this.db
        .prepare(
          `INSERT INTO transitions (tick, action, reason, before_state, after_state, created_at)
           VALUES (?, ?, ?, ?, ?, ?)`,
        )
        .run(
          options.tick,
          options.action,
          options.reason,
          current.state,
          JSON.stringify(validated),
          createdAt,
        );

      return revision;
    });

    const revision = tx();
    return { state: validated, revision };
  }

  recordDecisionRun(input: {
    tick: number;
    stateRevision: number;
    trajectory: unknown;
    finalAction: string | null;
  }): number {
    const result = this.db
      .prepare(
        `INSERT INTO decision_runs (tick, state_revision, trajectory, final_action, created_at)
         VALUES (?, ?, ?, ?, ?)`,
      )
      .run(
        input.tick,
        input.stateRevision,
        JSON.stringify(input.trajectory),
        input.finalAction,
        this.now().toISOString(),
      );
    return Number(result.lastInsertRowid);
  }

  recordAction(input: {
    tick: number;
    action: string;
    mode: string;
    reason: string;
    detail?: string;
  }): number {
    const result = this.db
      .prepare(
        `INSERT INTO actions (tick, action, mode, reason, detail, created_at)
         VALUES (?, ?, ?, ?, ?, ?)`,
      )
      .run(
        input.tick,
        input.action,
        input.mode,
        input.reason,
        input.detail ?? null,
        this.now().toISOString(),
      );
    return Number(result.lastInsertRowid);
  }

  /** Tick of the last executed (not merely proposed) action, if any. */
  lastExecutedActionTick(action: string): number | null {
    const row = this.db
      .prepare(
        `SELECT MAX(tick) AS tick FROM actions
         WHERE action = ? AND mode = 'execute'`,
      )
      .get(action) as { tick: number | null } | undefined;
    return row?.tick ?? null;
  }

  /** Last tick at which a human review item was queued or the on-call paged. */
  lastHumanReviewTick(): number | null {
    const row = this.db
      .prepare(
        `SELECT MAX(tick) AS tick FROM actions
         WHERE action IN ('queue_human_review', 'page_oncall')`,
      )
      .get() as { tick: number | null } | undefined;
    return row?.tick ?? null;
  }

  recentTransitions(limit = 20): StateTransition[] {
    const rows = this.db
      .prepare(
        `SELECT id, tick, action, reason, before_state, after_state, created_at
         FROM transitions ORDER BY id DESC LIMIT ?`,
      )
      .all(limit) as TransitionRow[];

    return rows.map((row) => ({
      id: row.id,
      tick: row.tick,
      action: row.action,
      reason: row.reason,
      before: this.parseState(row.before_state),
      after: this.parseState(row.after_state),
      createdAt: row.created_at,
    }));
  }

  recentDecisionRuns(limit = 10): DecisionRunRecord[] {
    const rows = this.db
      .prepare(
        `SELECT id, tick, state_revision, trajectory, final_action, created_at
         FROM decision_runs ORDER BY id DESC LIMIT ?`,
      )
      .all(limit) as DecisionRow[];

    return rows.map((row) => ({
      id: row.id,
      tick: row.tick,
      stateRevision: row.state_revision,
      trajectory: JSON.parse(row.trajectory) as unknown,
      finalAction: row.final_action,
      createdAt: row.created_at,
    }));
  }

  recentActions(limit = 20): ActionRecord[] {
    const rows = this.db
      .prepare(
        `SELECT id, tick, action, mode, reason, detail, created_at
         FROM actions ORDER BY id DESC LIMIT ?`,
      )
      .all(limit) as ActionRow[];

    return rows.map((row) => ({
      id: row.id,
      tick: row.tick,
      action: row.action,
      mode: row.mode,
      reason: row.reason,
      detail: row.detail,
      createdAt: row.created_at,
    }));
  }

  close(): void {
    if (this.closed) return;
    this.closed = true;
    this.db.close();
  }

  private parseState(raw: string): WorldState {
    const parsed = WorldStateSchema.safeParse(JSON.parse(raw) as unknown);
    if (!parsed.success) {
      throw new Error(`Persisted world state violates schema:\n${JSON.stringify(parsed.error.issues, null, 2)}`);
    }
    return parsed.data;
  }
}
