#ifndef PDL_EDGELLM_BRIDGE_H
#define PDL_EDGELLM_BRIDGE_H
#include <stddef.h>
#ifdef __cplusplus
extern "C" {
#endif
typedef struct pdl_edgellm_ctx pdl_edgellm_ctx;
pdl_edgellm_ctx* pdl_edgellm_create(const char* engine_dir, char* errbuf, size_t errlen);
void             pdl_edgellm_free(pdl_edgellm_ctx* ctx);
#ifdef __cplusplus
}
#endif
#endif
