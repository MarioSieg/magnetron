/*
** +---------------------------------------------------------------------+
** | (c) 2026 Mario Sieg <mario.sieg.64@gmail.com>                       |
** | Licensed under the Apache License, Version 2.0                      |
** |                                                                     |
** | Website : https://mariosieg.com                                     |
** | GitHub  : https://github.com/MarioSieg                              |
** | License : https://www.apache.org/licenses/LICENSE-2.0               |
** +---------------------------------------------------------------------+
*/

#include <prelude.hpp>

#include <core/mag_iter.h>

#include <algorithm>
#include <array>
#include <cstring>
#include <random>

namespace {
  [[nodiscard]] mag_coords_t make_coords(std::initializer_list<int64_t> shape, std::initializer_list<int64_t> strides = {}) {
    mag_coords_t c {};
    c.rank = static_cast<int64_t>(shape.size());
    int64_t k = 0;
    for (int64_t s : shape) c.shape[k++] = s;
    if (strides.size()) {
      k = 0;
      for (int64_t s : strides) c.strides[k++] = s;
    } else {
      int64_t acc = 1;
      for (int64_t d=c.rank-1; d >= 0; --d) { c.strides[d] = acc; acc *= c.shape[d]; }
    }
    return c;
  }

  /* Brute-force reference: unravel i over the output shape and apply numpy broadcasting per operand. */
  void ref_offsets(const mag_coords_t &out, const std::vector<const mag_coords_t *> &ins, int64_t i, int64_t *off) {
    int64_t idx[MAG_MAX_DIMS];
    for (int64_t d=out.rank-1; d >= 0; --d) { idx[d] = i % out.shape[d]; i /= out.shape[d]; }
    off[0] = 0;
    for (int64_t d=0; d < out.rank; ++d) off[0] += idx[d]*out.strides[d];
    for (size_t k=0; k < ins.size(); ++k) {
      const mag_coords_t &x = *ins[k];
      int64_t delta = out.rank - x.rank;
      int64_t o = 0;
      for (int64_t d=0; d < x.rank; ++d)
        if (x.shape[d] != 1) o += idx[d+delta]*x.strides[d];
      off[k+1] = o;
    }
  }

  /* Random strided view over a shape: random permutation, random step (possibly negative), random expand. */
  [[nodiscard]] mag_coords_t random_view(std::mt19937_64 &rng, const int64_t *shape, int64_t rank, bool allow_expand) {
    std::uniform_int_distribution<int> coin {0, 3};
    /* Base buffer layout in a permuted order. */
    std::vector<int64_t> perm(rank);
    for (int64_t d=0; d < rank; ++d) perm[d] = d;
    if (coin(rng) != 0) std::shuffle(perm.begin(), perm.end(), rng);
    mag_coords_t c {};
    c.rank = rank;
    int64_t acc = 1;
    for (int64_t j=rank-1; j >= 0; --j) {
      int64_t d = perm[j];
      int64_t step = coin(rng) == 0 ? 2 : 1;          /* Slicing with step. */
      int64_t sign = coin(rng) == 0 ? -1 : 1;         /* Negative strides (flip). */
      c.shape[d] = shape[d];
      c.strides[d] = sign*step*acc;
      acc *= shape[d]*step + 1;                       /* +1 padding breaks accidental contiguity sometimes. */
      if (coin(rng) == 0) acc -= 1;
    }
    if (allow_expand)
      for (int64_t d=0; d < rank; ++d)
        if (coin(rng) == 0) c.strides[d] = 0;        /* Expanded view (stride 0, size > 1). */
    return c;
  }

  void check_against_ref(const mag_coords_t &out, const std::vector<const mag_coords_t *> &ins, std::mt19937_64 &rng) {
    mag_iter_t it;
    ASSERT_TRUE(mag_iter_init(&it, &out, ins.data(), static_cast<int32_t>(ins.size())));
    int64_t numel = 1;
    for (int64_t d=0; d < out.rank; ++d) numel *= out.shape[d];
    ASSERT_EQ(it.numel, numel);
    ASSERT_GE(it.rank, 1);
    ASSERT_LE(it.rank, std::max<int64_t>(out.rank, 1));
    int64_t prod = 1;
    for (int32_t k=0; k < it.rank; ++k) prod *= it.shape[k];
    ASSERT_EQ(prod, numel);

    int64_t ref[MAG_ITER_MAX_OPS], got[MAG_ITER_MAX_OPS];
    int32_t got32[MAG_ITER_MAX_OPS];
    bool fits = mag_iter_fits_i32(&it);
    for (int64_t i=0; i < numel; ++i) {
      ref_offsets(out, ins, i, ref);
      mag_iter_offsets(&it, it.nops, i, got);
      for (int32_t op=0; op < it.nops; ++op)
        ASSERT_EQ(got[op], ref[op]) << "random access, i=" << i << " op=" << op;
      if (fits) {
        mag_iter_offsets_i32(&it, it.nops, static_cast<int32_t>(i), got32);
        for (int32_t op=0; op < it.nops; ++op)
          ASSERT_EQ(got32[op], ref[op]) << "random access i32, i=" << i << " op=" << op;
      }
    }
    if (mag_iter_is_contiguous(&it)) /* Contiguous plans must map element i to offset i everywhere. */
      for (int64_t i=0; i < numel; ++i) {
        ref_offsets(out, ins, i, ref);
        for (int32_t op=0; op < it.nops; ++op) ASSERT_EQ(ref[op], i);
      }

    /* Row walk over a random sub-range, as a CPU thread would see it. */
    std::uniform_int_distribution<int64_t> pick {0, numel};
    int64_t a = pick(rng), b = pick(rng);
    if (a > b) std::swap(a, b);
    mag_iter_rows_t rows;
    mag_iter_rows_begin(&it, &rows, a, b);
    int64_t i = a;
    while (mag_iter_rows_next(&it, &rows)) {
      ASSERT_GT(rows.len, 0);
      ASSERT_LE(rows.len, mag_iter_inner_len(&it));
      for (int64_t t=0; t < rows.len; ++t, ++i) {
        ref_offsets(out, ins, i, ref);
        for (int32_t op=0; op < it.nops; ++op)
          ASSERT_EQ(rows.off[op] + t*mag_iter_inner_step(&it, op), ref[op]) << "row walk, i=" << i << " op=" << op;
      }
    }
    ASSERT_EQ(i, b);
  }

  /*
  ** Reordered plan: the flat index is no longer logical, so compare the set of offset tuples instead.
  ** Also checks that the output is walked in memory order and that the row walk agrees with random access.
  */
  void check_reordered(const mag_coords_t &out, const std::vector<const mag_coords_t *> &ins, std::mt19937_64 &rng) {
    mag_iter_t base, it;
    ASSERT_TRUE(mag_iter_init(&base, &out, ins.data(), static_cast<int32_t>(ins.size())));
    it = base;
    mag_iter_reorder_dims(&it);
    ASSERT_EQ(it.numel, base.numel);
    ASSERT_EQ(it.nops, base.nops);
    ASSERT_GE(it.rank, 1);
    ASSERT_LE(it.rank, base.rank);
    for (int32_t k=0; k+1 < it.rank; ++k) /* Output strides are never 0, so they decide the order. */
      ASSERT_GE(std::llabs(it.strides[0][k]), std::llabs(it.strides[0][k+1])) << "dim " << k;

    using tuple = std::array<int64_t, MAG_ITER_MAX_OPS>;
    std::vector<tuple> ref, got;
    for (int64_t i=0; i < it.numel; ++i) {
      tuple t {};
      ref_offsets(out, ins, i, t.data());
      ref.push_back(t);
      tuple g {};
      mag_iter_offsets(&it, it.nops, i, g.data());
      got.push_back(g);
    }
    std::vector<tuple> got_in_order = got;
    std::sort(ref.begin(), ref.end());
    std::sort(got.begin(), got.end());
    ASSERT_EQ(got, ref) << "reordered plan is not a bijection onto the same elements";

    std::uniform_int_distribution<int64_t> pick {0, it.numel};
    int64_t a = pick(rng), b = pick(rng);
    if (a > b) std::swap(a, b);
    mag_iter_rows_t rows;
    mag_iter_rows_begin(&it, &rows, a, b);
    int64_t i = a;
    while (mag_iter_rows_next(&it, &rows)) {
      for (int64_t t=0; t < rows.len; ++t, ++i)
        for (int32_t op=0; op < it.nops; ++op)
          ASSERT_EQ(rows.off[op] + t*mag_iter_inner_step(&it, op), got_in_order[i][op]) << "row walk, i=" << i << " op=" << op;
    }
    ASSERT_EQ(i, b);
  }
}

TEST(iter, contiguous_collapses_to_rank1) {
  mag_coords_t r = make_coords({2, 3, 4, 5});
  mag_coords_t x = make_coords({2, 3, 4, 5});
  const mag_coords_t *ins[] = {&x};
  mag_iter_t it;
  ASSERT_TRUE(mag_iter_init(&it, &r, ins, 1));
  ASSERT_EQ(it.rank, 1);
  ASSERT_EQ(it.shape[0], 120);
  ASSERT_EQ(mag_iter_inner_step(&it, 0), 1);
  ASSERT_EQ(mag_iter_inner_step(&it, 1), 1);
  ASSERT_TRUE(mag_iter_is_flat(&it));
  ASSERT_TRUE(mag_iter_is_contiguous(&it));
}

TEST(iter, scalar_broadcast_is_flat) {
  mag_coords_t r = make_coords({4, 8});
  mag_coords_t x = make_coords({4, 8});
  mag_coords_t y = make_coords({});
  const mag_coords_t *ins[] = {&x, &y};
  mag_iter_t it;
  ASSERT_TRUE(mag_iter_init(&it, &r, ins, 2));
  ASSERT_EQ(it.rank, 1);
  ASSERT_EQ(mag_iter_inner_step(&it, 2), 0);
  ASSERT_TRUE(mag_iter_is_flat(&it));
  ASSERT_FALSE(mag_iter_is_contiguous(&it)); /* y is broadcast: offset != i. */
}

TEST(iter, row_broadcast_keeps_two_dims) {
  mag_coords_t r = make_coords({6, 7, 8});
  mag_coords_t x = make_coords({6, 7, 8});
  mag_coords_t b = make_coords({8});  /* Bias added per row. */
  const mag_coords_t *ins[] = {&x, &b};
  mag_iter_t it;
  ASSERT_TRUE(mag_iter_init(&it, &r, ins, 2));
  ASSERT_EQ(it.rank, 2);
  ASSERT_EQ(it.shape[0], 42);
  ASSERT_EQ(it.shape[1], 8);
  ASSERT_EQ(it.strides[2][0], 0);
  ASSERT_EQ(mag_iter_inner_step(&it, 2), 1);
  ASSERT_FALSE(mag_iter_is_flat(&it));
}

TEST(iter, transpose_input) {
  mag_coords_t r = make_coords({3, 5});
  mag_coords_t x = make_coords({3, 5}, {1, 3});
  const mag_coords_t *ins[] = {&x};
  mag_iter_t it;
  ASSERT_TRUE(mag_iter_init(&it, &r, ins, 1));
  ASSERT_EQ(it.rank, 2);
  ASSERT_EQ(mag_iter_inner_step(&it, 0), 1);
  ASSERT_EQ(mag_iter_inner_step(&it, 1), 3);
}

TEST(iter, size1_dims_dropped) {
  mag_coords_t r = make_coords({1, 4, 1, 1, 6, 1});
  mag_iter_t it;
  ASSERT_TRUE(mag_iter_init(&it, &r, nullptr, 0));
  ASSERT_EQ(it.rank, 1);
  ASSERT_EQ(it.shape[0], 24);
}

TEST(iter, scalar_and_empty) {
  mag_coords_t s = make_coords({});
  mag_iter_t it;
  ASSERT_TRUE(mag_iter_init(&it, &s, nullptr, 0));
  ASSERT_EQ(it.rank, 1);
  ASSERT_EQ(it.numel, 1);
  int64_t off[MAG_ITER_MAX_OPS];
  mag_iter_offsets(&it, it.nops, 0, off);
  ASSERT_EQ(off[0], 0);

  mag_coords_t e = make_coords({3, 0, 4});
  ASSERT_TRUE(mag_iter_init(&it, &e, nullptr, 0));
  ASSERT_EQ(it.numel, 0);
  mag_iter_rows_t rows;
  mag_iter_rows_begin(&it, &rows, 0, 100);
  ASSERT_FALSE(mag_iter_rows_next(&it, &rows));
}

TEST(iter, rejects_invalid) {
  mag_coords_t r = make_coords({3, 4});
  mag_coords_t bad = make_coords({5});
  mag_coords_t big = make_coords({2, 3, 4});
  mag_iter_t it;
  const mag_coords_t *ins1[] = {&bad};
  ASSERT_FALSE(mag_iter_init(&it, &r, ins1, 1));
  const mag_coords_t *ins2[] = {&big};
  ASSERT_FALSE(mag_iter_init(&it, &r, ins2, 1));
  const mag_coords_t *ins4[] = {&r, &r, &r, &r};
  ASSERT_FALSE(mag_iter_init(&it, &r, ins4, 4));
}

TEST(iter, fits_i32) {
  mag_coords_t r = make_coords({1024, 1024});
  mag_iter_t it;
  ASSERT_TRUE(mag_iter_init(&it, &r, nullptr, 0));
  ASSERT_TRUE(mag_iter_fits_i32(&it));
  mag_coords_t huge = make_coords({4, 1024}, {int64_t{1}<<30, 1});
  ASSERT_TRUE(mag_iter_init(&it, &huge, nullptr, 0));
  ASSERT_FALSE(mag_iter_fits_i32(&it));
}

TEST(iter, random_views_match_reference) {
  std::mt19937_64 rng {0x5eed};
  std::uniform_int_distribution<int64_t> rank_dist {0, 6};
  std::uniform_int_distribution<int64_t> dim_dist {1, 5};
  std::uniform_int_distribution<int> nin_dist {0, MAG_ITER_MAX_OPS-1};
  std::uniform_int_distribution<int> coin {0, 2};
  for (int iter=0; iter < 2000; ++iter) {
    int64_t rank = rank_dist(rng);
    int64_t shape[MAG_MAX_DIMS];
    for (int64_t d=0; d < rank; ++d) shape[d] = coin(rng) == 0 ? 1 : dim_dist(rng);
    mag_coords_t out = random_view(rng, shape, rank, false);
    int nin = nin_dist(rng);
    std::vector<mag_coords_t> in_storage(nin);
    std::vector<const mag_coords_t *> ins(nin);
    for (int k=0; k < nin; ++k) {
      /* Input: drop some leading dims and set some dims to 1 to exercise broadcasting. */
      int64_t drop = rank > 0 ? std::uniform_int_distribution<int64_t>{0, rank}(rng) : 0;
      if (coin(rng) != 0) drop = 0;
      int64_t xr = rank - drop;
      int64_t xs[MAG_MAX_DIMS];
      for (int64_t d=0; d < xr; ++d) xs[d] = coin(rng) == 0 ? 1 : shape[d+drop];
      in_storage[k] = random_view(rng, xs, xr, true);
      ins[k] = &in_storage[k];
    }
    SCOPED_TRACE("iteration " + std::to_string(iter));
    check_against_ref(out, ins, rng);
    if (HasFatalFailure()) return;
    check_reordered(out, ins, rng);
    if (HasFatalFailure()) return;
  }
}

TEST(iter, reorder_same_permuted_layout_is_contiguous) {
  /* x.T.exp(): output inherits the transposed layout, so in memory order it's one contiguous run. */
  mag_coords_t r = make_coords({5, 3}, {1, 5});
  mag_coords_t x = make_coords({5, 3}, {1, 5});
  const mag_coords_t *ins[] = {&x};
  mag_iter_t it;
  ASSERT_TRUE(mag_iter_init(&it, &r, ins, 1));
  ASSERT_EQ(it.rank, 2);
  mag_iter_reorder_dims(&it);
  ASSERT_EQ(it.rank, 1);
  ASSERT_EQ(it.shape[0], 15);
  ASSERT_TRUE(mag_iter_is_contiguous(&it));
}

TEST(iter, reorder_follows_output) {
  /* Contiguous output, transposed input: already in output memory order, nothing changes. */
  mag_coords_t r = make_coords({3, 5});
  mag_coords_t x = make_coords({3, 5}, {1, 3});
  const mag_coords_t *ins[] = {&x};
  mag_iter_t it, re;
  ASSERT_TRUE(mag_iter_init(&it, &r, ins, 1));
  re = it;
  mag_iter_reorder_dims(&re);
  ASSERT_EQ(std::memcmp(&it, &re, sizeof(it)), 0);

  /* Transposed output (buf.T.add_(y)), contiguous input: output becomes the contiguous inner run. */
  mag_coords_t rt = make_coords({3, 5}, {1, 3});
  mag_coords_t y = make_coords({3, 5});
  const mag_coords_t *ins2[] = {&y};
  ASSERT_TRUE(mag_iter_init(&it, &rt, ins2, 1));
  ASSERT_EQ(mag_iter_inner_step(&it, 0), 3);
  mag_iter_reorder_dims(&it);
  ASSERT_EQ(it.rank, 2);
  ASSERT_EQ(mag_iter_inner_step(&it, 0), 1);
  ASSERT_EQ(mag_iter_inner_step(&it, 1), 5);
}

TEST(iter, reorder_ignores_broadcast_strides) {
  /* Row-broadcast bias: output order wins, the broadcast input (stride 0) never decides. */
  mag_coords_t r = make_coords({4, 6}, {1, 4});
  mag_coords_t bias = make_coords({6});
  const mag_coords_t *ins[] = {&bias};
  mag_iter_t it;
  ASSERT_TRUE(mag_iter_init(&it, &r, ins, 1));
  mag_iter_reorder_dims(&it);
  ASSERT_EQ(it.rank, 2);
  ASSERT_EQ(it.shape[0], 6);
  ASSERT_EQ(it.shape[1], 4);
  ASSERT_EQ(mag_iter_inner_step(&it, 0), 1);
  ASSERT_EQ(mag_iter_inner_step(&it, 1), 0);
}
