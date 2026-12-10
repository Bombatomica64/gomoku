#!/usr/bin/env python3
"""Classify the ladder's `illegal-forbidden` forfeits.

Our rule (src/pattern.rs, is_free_three) counts a line as a free three when
one more stone makes an open four `.XXXX.` through the new move. A line that
is already a four (`XXX.X`, one stone from five) can pass that test too, so a
four-plus-three move is forbidden for us while many engines allow it. This
replays each forfeited game and reports, per forfeit, whether it was a plain
three-three or involved such a four.

  tools/ladder/forbidden.py ladder.jsonl
"""
import json
import sys

N = 19
DIRS = ((1, 0), (0, 1), (1, 1), (1, -1))


def replay(moves):
    board = {}
    for i, (x, y) in enumerate(moves):
        me = 1 + i % 2
        board[(x, y)] = me
        for dx, dy in DIRS + tuple((-a, -b) for a, b in DIRS):
            a, b, c = (x + dx, y + dy), (x + 2 * dx, y + 2 * dy), (x + 3 * dx, y + 3 * dy)
            if board.get(a) == 3 - me and board.get(b) == 3 - me and board.get(c) == me:
                del board[a], board[b]
    return board


def line(board, x, y, dx, dy, me):
    """9 cells centred on (x, y): 0 empty, 1 own, 2 other/off-board."""
    out = []
    for k in range(-4, 5):
        i, j = x + k * dx, y + k * dy
        if not (0 <= i < N and 0 <= j < N):
            out.append(2)
        else:
            v = board.get((i, j), 0)
            out.append(0 if v == 0 else (1 if v == me else 2))
    return out


def free_three(cells):
    """Mirror of is_free_three in src/pattern.rs (centre stone already placed)."""
    cells = list(cells)
    for e in range(9):
        if e == 4 or cells[e] != 0:
            continue
        cells[e] = 1
        for a in range(4):
            if cells[a] == 0 and cells[a + 5] == 0 and all(cells[k] == 1 for k in range(a + 1, a + 5)) \
                    and a + 1 <= e <= a + 4:
                return True
        cells[e] = 0
    return False


def is_four(cells):
    """One more stone makes five through the centre."""
    for e in range(9):
        if cells[e] != 0:
            continue
        c = list(cells)
        c[e] = 1
        for a in range(5):
            if a <= 4 <= a + 4 and all(c[k] == 1 for k in range(a, a + 5)):
                return True
    return False


def main():
    for raw in open(sys.argv[1]):
        r = json.loads(raw)
        if not r.get("reason", "").startswith("illegal-forbidden"):
            continue
        x, y = map(int, r["reason"].rsplit("-", 1)[1].split(","))
        moves = [tuple(map(int, m.split(","))) for m in r["moves"].split(";")]
        board = replay(moves)
        me = 1 + len(moves) % 2
        board[(x, y)] = me
        threes = []
        for dx, dy in DIRS:
            c = line(board, x, y, dx, dy, me)
            if free_three(c):
                threes.append("four" if is_four(c) else "three")
        offender = r["black"] if me == 1 else r["white"]
        kind = "3x3" if threes.count("three") >= 2 else "4x3 (a counted three is already a four)"
        print(f"{offender:<14} {x},{y} ply {len(moves) + 1}: {kind}  lines={threes}")


if __name__ == "__main__":
    main()
