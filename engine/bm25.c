/* BM25 scorer plugin (k1 1.2, b 0.75) and a raw loader for float vectors: index comparison */
#include <groonga.h>
#include <groonga/plugin.h>
#include <groonga/scorer.h>
#include <groonga/column.h>
#include <math.h>
#include <stdlib.h>
static __thread grn_ctx *cached_ctx;
static __thread grn_column_cache *lens;
static double bm25(grn_ctx *ctx, grn_scorer_matched_record *r) {
  static double avgdl = 0;
  if (avgdl == 0) avgdl = atof(getenv("BM25_AVGDL"));
  if (cached_ctx != ctx) {
    grn_obj *t = grn_scorer_matched_record_get_table(ctx, r);
    lens = grn_column_cache_open(ctx, grn_obj_column(ctx, t, "len", 3));
    cached_ctx = ctx;
  }
  size_t size = 0;
  int32_t *dl = grn_column_cache_ref(ctx, lens, grn_scorer_matched_record_get_id(ctx, r), &size);
  double tf = grn_scorer_matched_record_get_n_occurrences(ctx, r);
  double n = (double)grn_scorer_matched_record_get_n_documents(ctx, r);
  double df = (double)grn_scorer_matched_record_get_n_candidates(ctx, r) / grn_scorer_matched_record_get_n_tokens(ctx, r);
  if (df > n) df = n;
  return log(1 + (n - df + 0.5) / (df + 0.5)) * tf * 2.2 / (tf + 1.2 * (0.25 + 0.75 * (dl ? *dl : avgdl) / avgdl));
}
grn_rc GRN_PLUGIN_INIT(grn_ctx *ctx) { return GRN_SUCCESS; }
grn_rc GRN_PLUGIN_REGISTER(grn_ctx *ctx) { return grn_scorer_register(ctx, "scorer_bm25", -1, bm25); }
grn_rc GRN_PLUGIN_FIN(grn_ctx *ctx) { return GRN_SUCCESS; }

GRN_PLUGIN_EXPORT int load_vectors(grn_ctx *ctx, const char *table, const char *column, const float *v, int n, int dim) {
  grn_obj *t = grn_ctx_get(ctx, table, -1), *c = grn_ctx_get(ctx, column, -1), b;
  if (!t || !c) return -1;
  for (int i = 0; i < n; i++) {
    int64_t key = i;
    grn_id id = grn_table_add(ctx, t, &key, sizeof(key), NULL);
    GRN_FLOAT32_INIT(&b, GRN_OBJ_VECTOR);
    grn_bulk_write(ctx, &b, (const char *)(v + (size_t)i * dim), dim * sizeof(float));
    grn_obj_set_value(ctx, c, id, &b, GRN_OBJ_SET);
    GRN_OBJ_FIN(ctx, &b);
    if (ctx->rc) return ctx->rc;
  }
  return 0;
}
