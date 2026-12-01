#include "edgellm_bridge.h"
#include <runtime/llmInferenceRuntime.h>
#include <cstring>
#include <memory>
#include <string>

struct pdl_edgellm_ctx {
  std::string engine_dir;
};

extern "C" {
pdl_edgellm_ctx* pdl_edgellm_create(const char* engine_dir, char* errbuf, size_t errlen) {
  (void)errbuf; (void)errlen;
  auto ctx = std::make_unique<pdl_edgellm_ctx>();
  ctx->engine_dir = engine_dir ? engine_dir : "";
  return ctx.release();
}
void pdl_edgellm_free(pdl_edgellm_ctx* ctx) { delete ctx; }
}
