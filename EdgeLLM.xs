#define PERL_NO_GET_CONTEXT
#include "EXTERN.h"
#include "perl.h"
#include "XSUB.h"
#include "edgellm_bridge.h"

MODULE = PDL::ML::Engine::TensorRT::EdgeLLM  PACKAGE = PDL::ML::Engine::TensorRT::EdgeLLM

IV
_xs_create(const char* engine_dir)
  CODE:
    char err[512] = {0};
    pdl_edgellm_ctx* ctx = pdl_edgellm_create(engine_dir, err, sizeof(err));
    if (!ctx) croak("PDL::ML::Engine::TensorRT::EdgeLLM: %s", err[0] ? err : "init failed");
    RETVAL = PTR2IV(ctx);
  OUTPUT:
    RETVAL

void
_xs_free(IV ptr)
  CODE:
    if (ptr) pdl_edgellm_free(INT2PTR(pdl_edgellm_ctx*, ptr));
