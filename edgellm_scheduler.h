#ifndef PDL_EDGELLM_SCHEDULER_H
#define PDL_EDGELLM_SCHEDULER_H
#include <stddef.h>
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif

/* Requests and results are JSON text, so that this interface stays the same
 * when fields are added. Returned strings are freed with pdl_edgellm_free_buf. */
typedef struct pdl_edgellm_sched pdl_edgellm_sched;

/* Tell Edge-LLM where the plugin is that this module was built with. */
void pdl_edgellm_set_plugin_path(void);

/* NULL on failure, with the reason in errbuf. */
pdl_edgellm_sched* pdl_edgellm_sched_create(
    const char* config_json, size_t config_len, char* errbuf, size_t errlen);
void pdl_edgellm_sched_free(pdl_edgellm_sched* s);

/* A request ID, or 0 on failure. *busy is set if the queue is full. */
int64_t pdl_edgellm_sched_submit(
    pdl_edgellm_sched* s, const char* request_json, size_t request_len,
    int* busy, char* errbuf, size_t errlen);

/* The next piece of output, waiting for up to timeout_ms.
 * Returns 1 with *out set, 0 if there is none yet, or -1 on failure. */
int pdl_edgellm_sched_next(
    pdl_edgellm_sched* s, int64_t id, int timeout_ms,
    char** out, size_t* out_len, char* errbuf, size_t errlen);

/* Stop a request and forget it. Unknown IDs are ignored. */
void pdl_edgellm_sched_cancel(pdl_edgellm_sched* s, int64_t id);

/* Queue, prompt-reuse, and health figures. Returns 1, or -1 on failure. */
int pdl_edgellm_sched_status(
    pdl_edgellm_sched* s, char** out, size_t* out_len, char* errbuf, size_t errlen);

#ifdef __cplusplus
}
#endif
#endif
