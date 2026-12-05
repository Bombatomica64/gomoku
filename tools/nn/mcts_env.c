/*
 * Fast C99 Gomoku (42 subject rules) + batched PUCT MCTS engine for GPU RL.
 *
 * Rules match src/board.rs and src/pattern.rs bit-for-bit:
 *   - 19x19 board with 4-cell wall border (27x27 padded array).
 *   - Captures: X O O X removes the pair; 5 captured pairs win.
 *   - Pending five: a 5+ in a row is pending if the opponent can capture to
 *     break every five or win by reaching 5 captured pairs.
 *   - No double-three: forbidden if playing the cell creates >= 2 free threes
 *     (exact 65536-entry line table from src/pattern.rs) and does not capture.
 *
 * Compile:
 *   gcc -O3 -march=native -shared -fPIC tools/nn/mcts_env.c -lm -o libmcts_env.so
 * (On Kaggle / portable builds omit -march=native.)
 */

#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#define N 19
#define PAD 4
#define W (N + 2 * PAD)
#define SIZE (W * W)
#define CELLS (N * N)

#define EMPTY 0
#define WALL 3
#define BLACK 0
#define WHITE 1

#define ST_ONGOING 0
#define ST_WIN_BLACK 1
#define ST_WIN_WHITE 2
#define ST_DRAW 3

#define RL_K 16

static const int DIR[4] = {1, W, W + 1, W - 1};
static const int RAYS[8] = {1, -1, W, -W, W + 1, -(W + 1), W - 1, -(W - 1)};

static uint8_t FREE_THREE[2][65536];
static int TABLES_READY = 0;

static inline int slot_of(int i) {
    return i < 0 ? (i + 4) : (i + 3);
}

static inline int pos_of(int x, int y) {
    return (y + PAD) * W + (x + PAD);
}

static inline int cell_idx_of(int p) {
    int x = p % W - PAD;
    int y = p / W - PAD;
    return y * N + x;
}

static inline int pos_from_cell_idx(int idx) {
    return pos_of(idx % N, idx / N);
}

static uint8_t compute_free_three(uint16_t key, uint8_t me) {
    uint8_t line[9];
    for (int i = -4; i <= 4; i++) {
        if (i == 0) {
            line[i + 4] = me;
        } else {
            line[i + 4] = (uint8_t)((key >> (2 * slot_of(i))) & 3);
        }
    }
    for (int e = 0; e < 9; e++) {
        if (e == 4 || line[e] != EMPTY) continue;
        line[e] = me;
        for (int a = 0; a <= 3; a++) {
            if (line[a] == EMPTY && line[a + 5] == EMPTY &&
                e >= a + 1 && e <= a + 4 &&
                line[a + 1] == me && line[a + 2] == me &&
                line[a + 3] == me && line[a + 4] == me) {
                return 1;
            }
        }
        line[e] = EMPTY;
    }
    return 0;
}

void mcts_init_tables(void) {
    if (TABLES_READY) return;
    for (int p = 0; p < 2; p++) {
        uint8_t me = (uint8_t)(p + 1);
        for (uint32_t k = 0; k < 65536; k++) {
            FREE_THREE[p][k] = compute_free_three((uint16_t)k, me);
        }
    }
    TABLES_READY = 1;
}

/* ------------------------------------------------------------------ Board */

typedef struct {
    uint8_t cells[SIZE];
    uint16_t keys[SIZE][4];
    uint8_t near[SIZE];
    uint8_t captures[2];
    uint8_t side;
    uint8_t pending;
    uint16_t stones;
    uint16_t ply;
} Board;

static void board_init(Board *b) {
    mcts_init_tables();
    memset(b, 0, sizeof(Board));
    memset(b->cells, WALL, SIZE);
    for (int y = 0; y < N; y++) {
        for (int x = 0; x < N; x++) {
            b->cells[pos_of(x, y)] = EMPTY;
        }
    }
    for (int c = 0; c < SIZE; c++) {
        for (int d = 0; d < 4; d++) {
            uint16_t key = 0;
            for (int i = -4; i <= 4; i++) {
                if (i == 0) continue;
                int n = c + i * DIR[d];
                uint8_t v = (n < 0 || n >= SIZE) ? WALL : b->cells[n];
                key |= (uint16_t)v << (2 * slot_of(i));
            }
            b->keys[c][d] = key;
        }
    }
}

static inline void board_set_cell(Board *b, int s, uint8_t code) {
    uint8_t old = b->cells[s];
    if (old == code) return;
    if (old == EMPTY) b->stones++;
    b->cells[s] = code;
    if (code == EMPTY) b->stones--;
    uint16_t diff = (uint16_t)(old ^ code);
    for (int d = 0; d < 4; d++) {
        int off = DIR[d];
        for (int k = 1; k <= 4; k++) {
            b->keys[s - k * off][d] ^= (uint16_t)(diff << (2 * slot_of(k)));
            b->keys[s + k * off][d] ^= (uint16_t)(diff << (2 * slot_of(-k)));
        }
    }
    if ((old == EMPTY) != (code == EMPTY)) {
        int delta = (code == EMPTY) ? -1 : 1;
        for (int dy = -2; dy <= 2; dy++) {
            for (int dx = -2; dx <= 2; dx++) {
                b->near[s + dy * W + dx] = (uint8_t)((int)b->near[s + dy * W + dx] + delta);
            }
        }
    }
}

static inline int captures_at(const Board *b, int s, uint8_t player) {
    uint8_t me = (uint8_t)(player + 1);
    uint8_t op = (uint8_t)(2 - player);
    for (int r = 0; r < 8; r++) {
        int d = RAYS[r];
        if (b->cells[s + d] == op && b->cells[s + 2 * d] == op && b->cells[s + 3 * d] == me) {
            return 1;
        }
    }
    return 0;
}

static inline int is_double_three(const Board *b, int s, uint8_t player) {
    const uint16_t *k = b->keys[s];
    const uint8_t *ft = FREE_THREE[player];
    int cnt = ft[k[0]] + ft[k[1]] + ft[k[2]] + ft[k[3]];
    return cnt >= 2 && !captures_at(b, s, player);
}

static inline int board_is_legal(const Board *b, int s, uint8_t player) {
    return b->cells[s] == EMPTY && !is_double_three(b, s, player);
}

static inline int run_len_raw(const uint8_t *cells, int s, int d, uint8_t code) {
    int n = 1;
    int c = s + d;
    while (cells[c] == code) { n++; c += d; }
    c = s - d;
    while (cells[c] == code) { n++; c -= d; }
    return n;
}

static inline int makes_five(const Board *b, int s, uint8_t code) {
    for (int d = 0; d < 4; d++) {
        if (run_len_raw(b->cells, s, DIR[d], code) >= 5) return 1;
    }
    return 0;
}

static int has_five_raw(const uint8_t *cells, uint8_t player) {
    uint8_t code = (uint8_t)(player + 1);
    for (int y = 0; y < N; y++) {
        for (int x = 0; x < N; x++) {
            int s = pos_of(x, y);
            if (cells[s] != code) continue;
            for (int d = 0; d < 4; d++) {
                int dir = DIR[d];
                if (cells[s - dir] == code) continue;
                int n = 0, c = s;
                while (cells[c] == code) { n++; c += dir; }
                if (n >= 5) return 1;
            }
        }
    }
    return 0;
}

static int five_breakable(const Board *b, uint8_t owner) {
    uint8_t breaker = (uint8_t)(1 - owner);
    uint8_t me = (uint8_t)(breaker + 1);
    uint8_t op = (uint8_t)(owner + 1);
    uint8_t tmp[SIZE];
    for (int y = 0; y < N; y++) {
        for (int x = 0; x < N; x++) {
            int c = pos_of(x, y);
            if (b->cells[c] != EMPTY) continue;
            if (!captures_at(b, c, breaker)) continue;
            /* Note: src/board.rs five_breakable tries every capture move (captures bypass double-three). */
            memcpy(tmp, b->cells, SIZE);
            tmp[c] = me;
            uint8_t n = b->captures[breaker];
            for (int r = 0; r < 8; r++) {
                int d = RAYS[r];
                if (tmp[c + d] == op && tmp[c + 2 * d] == op && tmp[c + 3 * d] == me) {
                    tmp[c + d] = EMPTY;
                    tmp[c + 2 * d] = EMPTY;
                    n++;
                }
            }
            if (n >= 5 || !has_five_raw(tmp, owner)) return 1;
        }
    }
    return 0;
}

static int board_make(Board *b, int s) {
    uint8_t p = b->side;
    uint8_t q = (uint8_t)(1 - p);
    uint8_t me = (uint8_t)(p + 1);
    uint8_t op = (uint8_t)(q + 1);
    board_set_cell(b, s, me);
    for (int r = 0; r < 8; r++) {
        int d = RAYS[r];
        int a = s + d;
        int c = s + 2 * d;
        if (b->cells[a] == op && b->cells[c] == op && b->cells[s + 3 * d] == me) {
            board_set_cell(b, a, EMPTY);
            board_set_cell(b, c, EMPTY);
            b->captures[p]++;
        }
    }
    b->side = q;
    b->ply++;

    if (b->captures[p] >= 5) {
        return p == BLACK ? ST_WIN_BLACK : ST_WIN_WHITE;
    }
    if (b->pending == q + 1) {
        if (has_five_raw(b->cells, q)) {
            return q == BLACK ? ST_WIN_BLACK : ST_WIN_WHITE;
        }
        b->pending = 0;
    }
    if (makes_five(b, s, me)) {
        if (five_breakable(b, p)) {
            b->pending = (uint8_t)(p + 1);
        } else {
            return p == BLACK ? ST_WIN_BLACK : ST_WIN_WHITE;
        }
    }
    if (b->stones == CELLS) {
        return ST_DRAW;
    }
    return ST_ONGOING;
}

static void board_encode(const Board *b, uint8_t *out_cells, uint8_t *out_caps) {
    uint8_t me = (uint8_t)(b->side + 1);
    for (int y = 0; y < N; y++) {
        for (int x = 0; x < N; x++) {
            uint8_t v = b->cells[pos_of(x, y)];
            out_cells[y * N + x] = (v == EMPTY) ? 0 : (v == me ? 1 : 2);
        }
    }
    out_caps[0] = b->captures[b->side];
    out_caps[1] = b->captures[1 - b->side];
}

/* Generate legal candidate moves as cell indices (0..360). */
static int board_candidates(const Board *b, uint16_t *out) {
    int n = 0;
    uint8_t me = b->side;
    uint8_t op = (uint8_t)(1 - me);
    if (b->stones == 0) {
        out[0] = (uint16_t)(9 * N + 9);
        return 1;
    }
    if (b->pending == op + 1) {
        /* Opponent has a pending five: only captures can save us. */
        for (int y = 0; y < N; y++) {
            for (int x = 0; x < N; x++) {
                int p = pos_of(x, y);
                if (b->cells[p] == EMPTY && captures_at(b, p, me)) {
                    out[n++] = (uint16_t)(y * N + x);
                }
            }
        }
        if (n > 0) return n;
    }
    /* Normal: legal empty cells within Chebyshev distance 2 of any stone. */
    for (int y = 0; y < N; y++) {
        for (int x = 0; x < N; x++) {
            int p = pos_of(x, y);
            if (b->cells[p] == EMPTY && b->near[p] > 0 && !is_double_three(b, p, me)) {
                out[n++] = (uint16_t)(y * N + x);
            }
        }
    }
    if (n == 0) {
        for (int y = 0; y < N; y++) {
            for (int x = 0; x < N; x++) {
                int p = pos_of(x, y);
                if (board_is_legal(b, p, me)) {
                    out[n++] = (uint16_t)(y * N + x);
                }
            }
        }
    }
    return n;
}

/* Verification hook for checking C rules against Rust Board. */
int mcts_verify_sequence(
    const uint16_t *moves, int n_moves,
    uint8_t *out_legal, uint8_t *out_status,
    uint8_t *out_caps, uint8_t *out_pending, uint8_t *out_cells
) {
    Board b;
    board_init(&b);
    for (int i = 0; i < n_moves; i++) {
        int p = pos_from_cell_idx((int)moves[i]);
        int leg = board_is_legal(&b, p, b.side);
        out_legal[i] = (uint8_t)leg;
        if (!leg) {
            out_status[i] = 255;
            return i;
        }
        int st = board_make(&b, p);
        out_status[i] = (uint8_t)st;
        if (st != ST_ONGOING) {
            board_encode(&b, out_cells, out_caps);
            *out_pending = b.pending;
            return i + 1;
        }
    }
    board_encode(&b, out_cells, out_caps);
    *out_pending = b.pending;
    return n_moves;
}

/* ------------------------------------------------------------------ RNG */

typedef struct {
    uint64_t s;
} Rng;

static inline uint64_t rng_next(Rng *r) {
    uint64_t x = r->s;
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    r->s = x;
    return x;
}

static inline double rng_u01(Rng *r) {
    return (double)(rng_next(r) >> 11) * (1.0 / 9007199254740992.0);
}

/* Marsaglia-Tsang Gamma(alpha, 1) for Dirichlet noise. */
static double rng_gamma(Rng *r, double alpha) {
    if (alpha < 1.0) {
        double u = rng_u01(r);
        if (u < 1e-12) u = 1e-12;
        return rng_gamma(r, alpha + 1.0) * pow(u, 1.0 / alpha);
    }
    double d = alpha - 1.0 / 3.0;
    double c = 1.0 / sqrt(9.0 * d);
    for (;;) {
        double x, v;
        do {
            double u1 = rng_u01(r);
            double u2 = rng_u01(r);
            if (u1 < 1e-12) u1 = 1e-12;
            x = sqrt(-2.0 * log(u1)) * cos(6.28318530717958647692 * u2);
            v = 1.0 + c * x;
        } while (v <= 0.0);
        v = v * v * v;
        double u = rng_u01(r);
        if (u < 1.0 - 0.0331 * (x * x) * (x * x)) return d * v;
        if (log(u) < 0.5 * x * x + d * (1.0 - v + log(v))) return d * v;
    }
}

/* ------------------------------------------------------------------ MCTS */

#define MAX_NODES_PER_GAME 2048
#define MAX_EDGES_PER_GAME 65536
#define MAX_PATH 256

typedef struct {
    uint16_t action;    /* 0..360 */
    uint32_t visits;
    float prior;
    float value_sum;    /* sum of values from parent's side perspective, in [-1, 1] */
    int32_t child;      /* -1 if unexpanded */
} Edge;

typedef struct {
    int32_t edge_start;
    uint16_t n_edges;
    uint8_t expanded;
    uint8_t terminal;   /* 0 ongoing, 1 win_black, 2 win_white, 3 draw */
    uint8_t side;       /* side to move at this node */
    uint32_t visits;
    float value_sum;    /* sum of values from this node's side perspective */
    float raw_v;        /* NN evaluation in [-1, 1] from this node's side perspective */
} Node;

typedef struct {
    Board root_board;
    int status;         /* ST_ONGOING .. ST_DRAW */
    int active;         /* 1 if currently searching a move */
    int sims_target;
    int sims_done;
    int add_noise;
    float dir_alpha;
    float noise_eps;
    float c_puct;
    float fpu_red;

    Node *nodes;
    Edge *edges;
    int32_t n_nodes;
    int32_t n_edges;

    /* Pending leaf waiting for NN evaluation. */
    int pending_eval;
    int32_t pending_node;
    Board pending_board;
    int32_t path_nodes[MAX_PATH];
    int32_t path_edges[MAX_PATH];
    int path_len;

    Rng rng;
} GameSlot;

typedef struct {
    int n_games;
    GameSlot *slots;
} MctsBatch;

MctsBatch *mcts_batch_create(int n_games, uint64_t seed) {
    mcts_init_tables();
    MctsBatch *mb = (MctsBatch *)calloc(1, sizeof(MctsBatch));
    mb->n_games = n_games;
    mb->slots = (GameSlot *)calloc((size_t)n_games, sizeof(GameSlot));
    for (int g = 0; g < n_games; g++) {
        GameSlot *gs = &mb->slots[g];
        gs->nodes = (Node *)malloc(MAX_NODES_PER_GAME * sizeof(Node));
        gs->edges = (Edge *)malloc(MAX_EDGES_PER_GAME * sizeof(Edge));
        gs->rng.s = (seed ^ ((uint64_t)(g + 1) * 0x9E3779B97F4A7C15ULL)) | 1ULL;
        for (int k = 0; k < 4; k++) rng_next(&gs->rng);
        board_init(&gs->root_board);
        gs->status = ST_ONGOING;
    }
    return mb;
}

void mcts_batch_destroy(MctsBatch *mb) {
    if (!mb) return;
    for (int g = 0; g < mb->n_games; g++) {
        free(mb->slots[g].nodes);
        free(mb->slots[g].edges);
    }
    free(mb->slots);
    free(mb);
}

/* Reset a game slot with either an empty board (open_n == 0) or random 3..7 stone
 * opening in the 9x9 centre (matching --arena / --gendata). */
int mcts_reset_game(MctsBatch *mb, int g, int random_opening) {
    GameSlot *gs = &mb->slots[g];
    board_init(&gs->root_board);
    gs->status = ST_ONGOING;
    gs->active = 0;
    gs->pending_eval = 0;
    if (random_opening) {
        int n = 3 + (int)(rng_next(&gs->rng) % 5);
        int tries = 0;
        while (gs->root_board.ply < n && tries < 100) {
            tries++;
            int x = (gs->root_board.ply == 0) ? 9 : (5 + (int)(rng_next(&gs->rng) % 9));
            int y = (gs->root_board.ply == 0) ? 9 : (5 + (int)(rng_next(&gs->rng) % 9));
            int p = pos_of(x, y);
            if (board_is_legal(&gs->root_board, p, gs->root_board.side)) {
                Board copy = gs->root_board;
                if (board_make(&copy, p) == ST_ONGOING) {
                    gs->root_board = copy;
                }
            }
        }
    }
    return (int)gs->root_board.ply;
}

/* Reset a game slot from an explicit opening sequence of cell indices (0..360). */
int mcts_reset_opening(MctsBatch *mb, int g, const uint16_t *moves, int n_moves) {
    GameSlot *gs = &mb->slots[g];
    board_init(&gs->root_board);
    gs->status = ST_ONGOING;
    gs->active = 0;
    gs->pending_eval = 0;
    for (int i = 0; i < n_moves; i++) {
        int p = pos_from_cell_idx((int)moves[i]);
        if (!board_is_legal(&gs->root_board, p, gs->root_board.side)) return -1;
        int st = board_make(&gs->root_board, p);
        if (st != ST_ONGOING) {
            gs->status = st;
            return -1;
        }
    }
    return (int)gs->root_board.ply;
}

void mcts_get_state(const MctsBatch *mb, int g, uint8_t *out_cells, uint8_t *out_caps, int *out_side, int *out_ply, int *out_status) {
    const GameSlot *gs = &mb->slots[g];
    board_encode(&gs->root_board, out_cells, out_caps);
    *out_side = (int)gs->root_board.side;
    *out_ply = (int)gs->root_board.ply;
    *out_status = gs->status;
}

void mcts_start_move(
    MctsBatch *mb, int g, int sims_target, int add_noise,
    float dir_alpha, float noise_eps, float c_puct, float fpu_red
) {
    GameSlot *gs = &mb->slots[g];
    gs->active = (gs->status == ST_ONGOING);
    gs->sims_target = sims_target;
    gs->sims_done = 0;
    gs->add_noise = add_noise;
    gs->dir_alpha = dir_alpha;
    gs->noise_eps = noise_eps;
    gs->c_puct = c_puct;
    gs->fpu_red = fpu_red;
    gs->pending_eval = 0;
    gs->n_nodes = 1;
    gs->n_edges = 0;
    memset(&gs->nodes[0], 0, sizeof(Node));
    gs->nodes[0].side = gs->root_board.side;
    gs->nodes[0].terminal = (uint8_t)gs->status;
}

static inline float terminal_value_for_side(int st, uint8_t side) {
    if (st == ST_DRAW) return 0.0f;
    uint8_t winner = (st == ST_WIN_BLACK) ? BLACK : WHITE;
    return (winner == side) ? 1.0f : -1.0f;
}

static void backprop(GameSlot *gs, float leaf_v) {
    /* leaf_v is from perspective of path_nodes[path_len - 1].side. */
    float v = leaf_v;
    for (int i = gs->path_len - 1; i >= 0; i--) {
        int32_t nid = gs->path_nodes[i];
        gs->nodes[nid].visits++;
        gs->nodes[nid].value_sum += v;
        if (i > 0) {
            int32_t eid = gs->path_edges[i - 1];
            /* Edge belongs to parent (path_nodes[i-1]), whose side is opposite of path_nodes[i]. */
            gs->edges[eid].visits++;
            gs->edges[eid].value_sum += (-v);
        }
        v = -v;
    }
    gs->sims_done++;
}

/* Advance all active games until each either needs an NN evaluation or finishes sims_target.
 * Returns number of leaves queued for NN evaluation. */
int mcts_step_select(
    MctsBatch *mb,
    uint8_t *out_cells,   /* [n_games * CELLS] */
    uint8_t *out_caps,    /* [n_games * 2] */
    int32_t *out_games,   /* [n_games] */
    int32_t *out_sides    /* [n_games] side to move at root of game (for A/B match routing) */
) {
    int n_eval = 0;
    for (int g = 0; g < mb->n_games; g++) {
        GameSlot *gs = &mb->slots[g];
        if (!gs->active || gs->pending_eval) continue;

        while (gs->sims_done < gs->sims_target) {
            Board b = gs->root_board;
            int32_t cur = 0;
            gs->path_len = 0;
            gs->path_nodes[gs->path_len++] = cur;

            /* Walk down expanded non-terminal nodes. */
            while (gs->nodes[cur].expanded && gs->nodes[cur].terminal == ST_ONGOING && gs->nodes[cur].n_edges > 0) {
                Node *nd = &gs->nodes[cur];
                int32_t e0 = nd->edge_start;
                int ne = nd->n_edges;
                float parent_q = (nd->visits > 0) ? (nd->value_sum / (float)nd->visits) : nd->raw_v;
                float fpu = parent_q - ((cur == 0) ? 0.05f : gs->fpu_red);
                float sqrt_n = sqrtf((float)(nd->visits > 0 ? nd->visits : 1));
                float cpuct = gs->c_puct;

                int32_t best_e = e0;
                float best_sc = -1e30f;
                for (int k = 0; k < ne; k++) {
                    Edge *e = &gs->edges[e0 + k];
                    float q = (e->visits > 0) ? (e->value_sum / (float)e->visits) : fpu;
                    float u = cpuct * e->prior * sqrt_n / (1.0f + (float)e->visits);
                    float sc = q + u;
                    if (sc > best_sc) {
                        best_sc = sc;
                        best_e = e0 + k;
                    }
                }
                Edge *be = &gs->edges[best_e];
                int st = board_make(&b, pos_from_cell_idx((int)be->action));
                if (be->child < 0) {
                    if (gs->n_nodes >= MAX_NODES_PER_GAME) {
                        /* Pool full: backprop terminal or FPU without allocating. */
                        float lv = (st != ST_ONGOING) ? terminal_value_for_side(st, b.side) : -fpu;
                        gs->edges[best_e].visits++;
                        gs->edges[best_e].value_sum += (-lv);
                        backprop(gs, -lv);
                        goto next_sim;
                    }
                    int32_t cid = gs->n_nodes++;
                    Node *cn = &gs->nodes[cid];
                    memset(cn, 0, sizeof(Node));
                    cn->side = b.side;
                    cn->terminal = (uint8_t)st;
                    be->child = cid;
                }
                if (gs->path_len >= MAX_PATH - 1) {
                    break;
                }
                gs->path_edges[gs->path_len - 1] = best_e;
                cur = be->child;
                gs->path_nodes[gs->path_len++] = cur;
            }

            Node *leaf = &gs->nodes[cur];
            if (leaf->terminal != ST_ONGOING) {
                float lv = terminal_value_for_side(leaf->terminal, leaf->side);
                backprop(gs, lv);
                continue;
            }
            if (leaf->expanded && leaf->n_edges == 0) {
                /* No legal moves: draw. */
                backprop(gs, 0.0f);
                continue;
            }
            /* Need NN evaluation for this leaf. */
            gs->pending_eval = 1;
            gs->pending_node = cur;
            gs->pending_board = b;
            board_encode(&b, out_cells + (size_t)n_eval * CELLS, out_caps + (size_t)n_eval * 2);
            out_games[n_eval] = g;
            out_sides[n_eval] = (int32_t)gs->root_board.side;
            n_eval++;
            break;
        next_sim:
            continue;
        }
    }
    return n_eval;
}

void mcts_step_expand(
    MctsBatch *mb,
    int n_eval,
    const int32_t *games,
    const float *pol_logits, /* [n_eval * CELLS] */
    const float *val_logits  /* [n_eval] */
) {
    uint16_t cands[CELLS];
    float probs[CELLS];
    float noise[CELLS];

    for (int i = 0; i < n_eval; i++) {
        int g = games[i];
        GameSlot *gs = &mb->slots[g];
        if (!gs->pending_eval) continue;
        gs->pending_eval = 0;

        Node *leaf = &gs->nodes[gs->pending_node];
        const float *pl = pol_logits + (size_t)i * CELLS;
        float vl = val_logits[i];
        /* sigmoid(vl) in (0, 1) -> v in (-1, 1) */
        float v_prob = 1.0f / (1.0f + expf(-vl));
        float v = 2.0f * v_prob - 1.0f;
        leaf->raw_v = v;

        if (!leaf->expanded) {
            int nc = board_candidates(&gs->pending_board, cands);
            if (nc > 0 && gs->n_edges + nc <= MAX_EDGES_PER_GAME) {
                /* Softmax over legal candidates. */
                float mx = -1e30f;
                for (int k = 0; k < nc; k++) {
                    float lv = pl[cands[k]];
                    if (lv > mx) mx = lv;
                }
                float sum = 0.0f;
                for (int k = 0; k < nc; k++) {
                    float e = expf(pl[cands[k]] - mx);
                    probs[k] = e;
                    sum += e;
                }
                float inv = (sum > 0.0f) ? (1.0f / sum) : (1.0f / (float)nc);
                for (int k = 0; k < nc; k++) probs[k] *= inv;

                /* Guarantee immediate winning moves get explored immediately. */
                uint8_t me_code = (uint8_t)(gs->pending_board.side + 1);
                int near_cap_win = gs->pending_board.captures[gs->pending_board.side] >= 4;
                int boosted = 0;
                for (int k = 0; k < nc; k++) {
                    int p = pos_from_cell_idx((int)cands[k]);
                    int imm = (near_cap_win && captures_at(&gs->pending_board, p, gs->pending_board.side));
                    if (!imm) {
                        /* Fast check if placing stone completes 5+ in a row. */
                        for (int d = 0; d < 4; d++) {
                            if (run_len_raw(gs->pending_board.cells, p, DIR[d], me_code) >= 5) {
                                imm = 1;
                                break;
                            }
                        }
                    }
                    if (imm && probs[k] < 0.25f) {
                        probs[k] = 0.25f;
                        boosted = 1;
                    }
                }
                if (boosted) {
                    float bsum = 0.0f;
                    for (int k = 0; k < nc; k++) bsum += probs[k];
                    for (int k = 0; k < nc; k++) probs[k] /= bsum;
                }

                /* Optional Dirichlet noise at root (dir_alpha <= 0 uses KataGo 10/nc). */
                if (gs->pending_node == 0 && gs->add_noise && nc > 1) {
                    double alpha = (gs->dir_alpha > 0.0f) ? (double)gs->dir_alpha : (10.0 / (double)nc);
                    if (alpha < 0.03) alpha = 0.03;
                    if (alpha > 0.5) alpha = 0.5;
                    double nsum = 0.0;
                    for (int k = 0; k < nc; k++) {
                        double gv = rng_gamma(&gs->rng, alpha);
                        noise[k] = (float)gv;
                        nsum += gv;
                    }
                    if (nsum > 0.0) {
                        float eps = gs->noise_eps;
                        float one_m = 1.0f - eps;
                        float ninv = (float)(1.0 / nsum);
                        for (int k = 0; k < nc; k++) {
                            probs[k] = one_m * probs[k] + eps * (noise[k] * ninv);
                        }
                    }
                }

                leaf->edge_start = gs->n_edges;
                leaf->n_edges = (uint16_t)nc;
                for (int k = 0; k < nc; k++) {
                    Edge *e = &gs->edges[gs->n_edges++];
                    e->action = cands[k];
                    e->prior = probs[k];
                    e->visits = 0;
                    e->value_sum = 0.0f;
                    e->child = -1;
                }
                leaf->expanded = 1;
            } else {
                leaf->expanded = 1;
                leaf->n_edges = 0;
            }
        }
        backprop(gs, v);
    }
}

/* Check which games finished sims_target and commit their chosen move.
 * Writes finished game indices to out_done_games and returns count. */
int mcts_poll_done(const MctsBatch *mb, int32_t *out_done_games) {
    int n = 0;
    for (int g = 0; g < mb->n_games; g++) {
        const GameSlot *gs = &mb->slots[g];
        if (gs->active && !gs->pending_eval && gs->sims_done >= gs->sims_target) {
            out_done_games[n++] = g;
        }
    }
    return n;
}

/* Extract policy distribution (top RL_K moves by visits), root Q in [0, 1],
 * sample move with temperature `temp` (<= 0 means argmax), apply move to board,
 * and return new board status. */
int mcts_finish_move(
    MctsBatch *mb, int g, float temp,
    uint16_t *out_pol_idx,   /* [RL_K] */
    float *out_pol_prob,     /* [RL_K] */
    float *out_q,
    uint16_t *out_move
) {
    GameSlot *gs = &mb->slots[g];
    gs->active = 0;
    Node *root = &gs->nodes[0];
    int ne = root->n_edges;
    int32_t e0 = root->edge_start;

    /* Root win probability in [0, 1] from root.side's perspective. */
    float q_signed = (root->visits > 0) ? (root->value_sum / (float)root->visits) : root->raw_v;
    *out_q = 0.5f * (q_signed + 1.0f);

    memset(out_pol_idx, 0, RL_K * sizeof(uint16_t));
    memset(out_pol_prob, 0, RL_K * sizeof(float));

    if (ne == 0) {
        *out_move = 0;
        gs->status = ST_DRAW;
        return gs->status;
    }

    /* Sort indices by visits descending (selection of top RL_K + total visit sum). */
    double tot_v = 0.0;
    int best_k = 0;
    uint32_t best_v = 0;
    for (int k = 0; k < ne; k++) {
        uint32_t v = gs->edges[e0 + k].visits;
        tot_v += (double)v;
        if (v > best_v || (v == best_v && gs->edges[e0 + k].prior > gs->edges[e0 + best_k].prior)) {
            best_v = v;
            best_k = k;
        }
    }

    /* Extract top RL_K edges by visits. */
    uint8_t used[CELLS];
    memset(used, 0, (size_t)ne);
    int top_n = ne < RL_K ? ne : RL_K;
    float psum = 0.0f;
    for (int t = 0; t < top_n; t++) {
        int bk = -1;
        uint32_t bv = 0;
        float bp = -1.0f;
        for (int k = 0; k < ne; k++) {
            if (used[k]) continue;
            uint32_t v = gs->edges[e0 + k].visits;
            float pr = gs->edges[e0 + k].prior;
            if (bk < 0 || v > bv || (v == bv && pr > bp)) {
                bk = k;
                bv = v;
                bp = pr;
            }
        }
        if (bk < 0) break;
        used[bk] = 1;
        out_pol_idx[t] = gs->edges[e0 + bk].action;
        float w = (tot_v > 0.0) ? (float)((double)bv / tot_v) : bp;
        out_pol_prob[t] = w;
        psum += w;
    }
    if (psum > 0.0f) {
        for (int t = 0; t < top_n; t++) out_pol_prob[t] /= psum;
    } else {
        out_pol_prob[0] = 1.0f;
    }

    /* Choose move to play. */
    int chosen_k = best_k;
    if (temp > 0.01f && tot_v > 0.0 && ne > 1) {
        double wsum = 0.0;
        double ws[CELLS];
        double inv_t = 1.0 / (double)temp;
        for (int k = 0; k < ne; k++) {
            uint32_t v = gs->edges[e0 + k].visits;
            ws[k] = (v > 0) ? pow((double)v, inv_t) : 0.0;
            wsum += ws[k];
        }
        if (wsum > 0.0) {
            double u = rng_u01(&gs->rng) * wsum;
            double acc = 0.0;
            for (int k = 0; k < ne; k++) {
                acc += ws[k];
                if (acc >= u) {
                    chosen_k = k;
                    break;
                }
            }
        }
    }

    uint16_t mv = gs->edges[e0 + chosen_k].action;
    *out_move = mv;
    gs->status = board_make(&gs->root_board, pos_from_cell_idx((int)mv));
    return gs->status;
}
