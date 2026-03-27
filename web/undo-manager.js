/**
 * undo-manager.js — Bounded undo stack
 *
 * Stores opaque action objects (typically `{ type, undo() }`) and
 * evicts the oldest entry when the stack exceeds `maxSize`.
 * No redo support — this is intentionally minimal.
 */

export class UndoManager {
  /**
   * @param {number} [maxSize=50] - Maximum number of undo actions to retain
   */
  constructor(maxSize = 50) {
    /** @type {Array<Object>} */
    this.stack = [];
    this.maxSize = maxSize;
  }

  /**
   * Record an undoable action. If the stack is full the oldest action
   * is silently discarded (FIFO eviction).
   * @param {Object} action - Opaque action object (caller defines shape)
   */
  push(action) {
    this.stack.push(action);
    if (this.stack.length > this.maxSize) this.stack.shift();
  }

  /**
   * Pop and return the most recent action, or `null` if the stack is empty.
   * @returns {Object|null}
   */
  pop() {
    return this.stack.pop() || null;
  }

  /** Whether there are any actions available to undo. */
  get canUndo() {
    return this.stack.length > 0;
  }

  /** Remove all stored actions. */
  clear() {
    this.stack = [];
  }
}
