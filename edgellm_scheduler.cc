// Binding for the TensorRT Edge-LLM request engine, which runs several requests
// at once, streams their tokens, and reuses prompts. Needs Edge-LLM 0.12.
#include "edgellm_scheduler.h"
#include <cstdlib>

extern "C" void pdl_edgellm_set_plugin_path(void) {
#ifdef PDL_EDGELLM_PLUGIN
  ::setenv("EDGELLM_PLUGIN_PATH", PDL_EDGELLM_PLUGIN, 0);
#endif
}

#if __has_include(<scheduler/requestEngine.h>)
#include <common/trtUtils.h>
#include <cuda_runtime_api.h>
#include <nlohmann/json.hpp>
#include <runtime/llmInferenceRuntime.h>
#include <runtime/modelArtifacts.h>
#include <runtime/streaming.h>
#include <scheduler/requestEngine.h>

#include <chrono>
#include <cstring>
#include <memory>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

using json = nlohmann::ordered_json;
namespace rt    = trt_edgellm::rt;
namespace sched = trt_edgellm::rt::scheduler;

namespace {

struct Stream {
  cudaStream_t s = nullptr;
  Stream() {
    cudaError_t e = cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking);
    if (e != cudaSuccess) throw std::runtime_error(cudaGetErrorString(e));
  }
  ~Stream() { if (s) cudaStreamDestroy(s); }
  Stream(Stream const&) = delete;
  Stream& operator=(Stream const&) = delete;
};

struct Active {
  sched::RequestHandle                handle;
  std::shared_ptr<rt::StreamChannel>  channel;
  bool                                failed = false; // the reason is still to be collected
};

void set_err(char* buf, size_t len, const char* msg) {
  if (!buf || len == 0) return;
  std::strncpy(buf, msg ? msg : "unknown error", len - 1);
  buf[len - 1] = '\0';
}

char* copy_out(json const& j, size_t* len) {
  std::string s = j.dump(-1, ' ', false, json::error_handler_t::replace);
  char* p = static_cast<char*>(std::malloc(s.size() + 1));
  if (!p) throw std::bad_alloc();
  std::memcpy(p, s.c_str(), s.size() + 1);
  *len = s.size();
  return p;
}

const char* reason_name(rt::FinishReason r) {
  switch (r) {
    case rt::FinishReason::kEndId:
    case rt::FinishReason::kStopWords:  return "stop";
    case rt::FinishReason::kLength:     return "length";
    case rt::FinishReason::kCancelled:  return "cancelled";
    case rt::FinishReason::kError:      return "error";
    default:                            return "";
  }
}

std::string text_of(json const& o, const char* key) {
  auto it = o.find(key);
  return it != o.end() && it->is_string() ? it->get<std::string>() : std::string();
}

// The JSON text of a value that may itself be JSON text, as OpenAI's tool-call
// arguments are. The key order is kept, so that a repeated conversation gives
// the same prompt and can be reused.
std::string object_text(json const& v) {
  if (v.is_string()) {
    auto s = v.get<std::string>();
    if (s.empty()) return "{}";
    json p = json::parse(s, nullptr, false);
    if (p.is_discarded()) throw std::invalid_argument("tool-call arguments are not valid JSON");
    return p.is_object() ? s : "{}";
  }
  return v.is_object() ? v.dump() : "{}";
}

rt::Message to_message(json const& m) {
  rt::Message out;
  out.role = m.at("role").get<std::string>();
  for (const char* key : { "reasoning_content", "reasoning" }) {
    if (out.hasReasoningContent || !m.contains(key)) continue;
    out.hasReasoningContent = true;
    out.reasoningContent    = text_of(m, key);
  }
  out.toolCallId = text_of(m, "tool_call_id");
  out.name       = text_of(m, "name");

  auto c = m.find("content");
  out.hasContent     = c != m.end();
  out.contentIsNull  = out.hasContent && c->is_null();
  out.contentIsArray = out.hasContent && c->is_array();
  if (out.hasContent && c->is_string()) {
    out.contents.push_back({ "text", c->get<std::string>() });
  } else if (out.contentIsArray) {
    for (auto const& item : *c) {
      if (item.is_string()) { out.contents.push_back({ "text", item.get<std::string>() }); continue; }
      std::string type = item.value("type", "text");
      if (type != "text" && type != "input_text")
        throw std::invalid_argument("message content of type " + type + " is not supported");
      out.contents.push_back({ "text", text_of(item, "text") });
    }
  }

  auto calls = m.find("tool_calls");
  if (calls != m.end() && calls->is_array() && !calls->empty()) {
    out.hasToolCalls = true;
    for (auto const& raw : *calls) {
      json const& f = raw.contains("function") ? raw.at("function") : raw;
      rt::Message::ToolCall call;
      call.id        = text_of(raw, "id");
      call.name      = text_of(f, "name");
      call.arguments = f.contains("arguments") ? object_text(f.at("arguments")) : "{}";
      out.toolCalls.push_back(std::move(call));
    }
  }
  return out;
}

rt::LLMGenerationRequest to_request(json const& j) {
  rt::LLMGenerationRequest r;
  rt::LLMGenerationRequest::Request item;
  for (auto const& m : j.at("messages")) item.messages.push_back(to_message(m));
  if (j.contains("stop")) item.stopStrings = j.at("stop").get<std::vector<std::string>>();
  if (j.contains("seed")) {
    item.samplingSeed = j.at("seed").get<uint64_t>();
    r.samplingSeed    = item.samplingSeed;
  }
  item.presencePenalty   = j.value("presence_penalty", 0.0f);
  item.frequencyPenalty  = j.value("frequency_penalty", 0.0f);
  item.repetitionPenalty = j.value("repetition_penalty", 1.0f);
  r.requests.push_back(std::move(item));

  r.temperature         = j.value("temperature", 1.0f);
  r.topP                = j.value("top_p", 1.0f);
  r.topK                = j.value("top_k", int64_t{1});
  r.maxGenerateLength   = j.value("max_tokens", int64_t{1024});
  r.applyChatTemplate   = j.value("apply_chat_template", true);
  r.addGenerationPrompt = true;
  r.enableThinking      = j.value("enable_thinking", false);
  r.reasoningEffort     = j.value("reasoning_effort", std::string());
  r.skipSpecialTokens   = j.value("skip_special_tokens", true);
  r.ignoreEos           = j.value("ignore_eos", false);
  if (!j.value("reuse_prompt", true)) r.contextCacheLookupPolicy = rt::ContextCacheLookupPolicy::kBypass;

  if (j.contains("tools")) {
    for (auto const& raw : j.at("tools")) {
      json const& f = raw.contains("function") ? raw.at("function") : raw;
      rt::ToolDefinition t;
      t.name           = f.at("name").get<std::string>();
      t.hasDescription = f.contains("description");
      t.description    = text_of(f, "description");
      t.hasParameters  = f.contains("parameters");
      if (t.hasParameters) t.parameters = f.at("parameters").dump();
      r.tools.push_back(std::move(t));
    }
  }
  r.parallelToolCalls = j.value("parallel_tool_calls", true);
  return r;
}

} // namespace

struct pdl_edgellm_sched {
  Stream                                                     stream;
  decltype(trt_edgellm::loadEdgellmPluginLib())              plugin;
  int32_t                                                    batch = 1;
  std::mutex                                                 mtx;
  std::unordered_map<int64_t, std::shared_ptr<Active>>       active;
  std::unique_ptr<sched::RequestEngine>                      engine; // last: its thread uses the stream
};

extern "C" {

pdl_edgellm_sched* pdl_edgellm_sched_create(
    const char* config_json, size_t config_len, char* errbuf, size_t errlen) {
  try {
    json const c = json::parse(config_json, config_json + config_len);
    auto s = std::make_unique<pdl_edgellm_sched>();
    s->plugin = trt_edgellm::loadEdgellmPluginLib();
    if (!s->plugin) throw std::runtime_error("cannot load the Edge-LLM TensorRT plugin");

    rt::DeploymentOptions o{};
    o.requiresSeatedAdmission        = true;
    o.engineDir                      = c.at("engine_dir").get<std::string>();
    o.checkpointDir                  = c.value("checkpoint_dir", std::string());
    o.contextCacheConfig.enabled     = c.value("reuse_prompts", true);
    o.contextCacheConfig.maxRecords  = c.value("max_records", 1024);
    o.contextCacheConfig.maxSnapshots = c.value("max_snapshots", 0);
    auto artifacts = rt::ModelArtifacts::loadFromEngineDir(o.engineDir, o.draftingConfig, o.checkpointDir,
        o.draftCheckpointDir, o.contextCacheConfig.enabled, s->stream.s, o.runtimeCachePath,
        o.offloadEmbedding, {}, o.requiresSeatedAdmission);
    auto runtime = std::make_unique<rt::LLMInferenceRuntime>(std::move(artifacts), std::move(o), s->stream.s);
    if (c.value("cuda_graph", true)) runtime->captureDecodingCUDAGraph(s->stream.s);

    sched::EngineConfig e;
    s->batch             = runtime->maxBatchSize();
    if (int32_t const limit = c.value("max_running", 0); limit > 0 && limit < s->batch) s->batch = limit;
    e.maxBatchSize       = s->batch;
    e.maxPendingRequests = c.value("max_pending", 64);
    e.scheduling.ifbSchedulingMode
        = sched::parseEnum<sched::IfbSchedulingMode>(c.value("scheduling", std::string("auto")));
    s->engine = std::make_unique<sched::RequestEngine>(std::move(runtime), s->stream.s, e);
    return s.release();
  } catch (std::exception const& e) {
    set_err(errbuf, errlen, e.what());
  } catch (...) {
    set_err(errbuf, errlen, "unknown C++ exception");
  }
  return nullptr;
}

void pdl_edgellm_sched_free(pdl_edgellm_sched* s) {
  if (!s) return;
  try {
    s->engine->shutdown(sched::ShutdownMode::kCancel);
    s->active.clear();
  } catch (...) {}
  delete s;
}

int64_t pdl_edgellm_sched_submit(
    pdl_edgellm_sched* s, const char* request_json, size_t request_len,
    int* busy, char* errbuf, size_t errlen) {
  *busy = 0;
  try {
    json const j = json::parse(request_json, request_json + request_len);
    auto request = to_request(j);
    auto a       = std::make_shared<Active>();
    a->channel   = rt::StreamChannel::create();
    a->channel->setSkipSpecialTokens(request.skipSpecialTokens);
    request.streamChannels = { a->channel };
    a->handle = s->engine->submit(std::move(request));
    int64_t id = static_cast<int64_t>(a->handle.id());
    std::lock_guard<std::mutex> lk(s->mtx);
    s->active[id] = std::move(a);
    return id;
  } catch (sched::SubmitError const& e) {
    *busy = 1;
    set_err(errbuf, errlen, e.what());
  } catch (std::exception const& e) {
    set_err(errbuf, errlen, e.what());
  } catch (...) {
    set_err(errbuf, errlen, "unknown C++ exception");
  }
  return 0;
}

int pdl_edgellm_sched_next(
    pdl_edgellm_sched* s, int64_t id, int timeout_ms,
    char** out, size_t* out_len, char* errbuf, size_t errlen) {
  try {
    std::shared_ptr<Active> a;
    {
      std::lock_guard<std::mutex> lk(s->mtx);
      auto it = s->active.find(id);
      if (it == s->active.end()) throw std::invalid_argument("unknown or finished request");
      a = it->second;
    }
    auto forget = [&] { std::lock_guard<std::mutex> lk(s->mtx); s->active.erase(id); };

    std::optional<rt::StreamChunk> chunk;
    if (!a->failed) {
      // Read before popping: the last piece is queued before the outcome is published.
      bool const over = a->handle.ready();
      chunk = timeout_ms > 0 && !over
          ? a->channel->waitPop(std::chrono::milliseconds(timeout_ms)) : a->channel->tryPop();
      if (!chunk && !over) return 0;
    }
    if (chunk) {
      json j = { { "text", chunk->text }, { "token_ids", chunk->tokenIds } };
      if (chunk->promptTokenCount >= 0)       j["prompt_tokens"] = chunk->promptTokenCount;
      if (chunk->reusedPromptTokenCount >= 0) j["reused_prompt_tokens"] = chunk->reusedPromptTokenCount;
      if (chunk->finished && chunk->reason == rt::FinishReason::kError) {
        a->failed = true; // report the text now, and the reason once it is known
      } else if (chunk->finished) {
        j["finished"]      = true;
        j["finish_reason"] = reason_name(chunk->reason);
      }
      *out = copy_out(j, out_len);
      if (j.contains("finished")) forget();
      return 1;
    }

    if (!a->handle.ready()) return 0;
    json j = { { "text", "" }, { "token_ids", json::array() }, { "finished", true }, { "finish_reason", "error" } };
    try {
      a->handle.get();
      if (a->failed) j["error"] = "generation failed";
      else j["finish_reason"] = "stop";
    } catch (std::exception const& e) {
      if (a->channel->isCancelled()) j["finish_reason"] = "cancelled";
      else j["error"] = e.what();
    }
    *out = copy_out(j, out_len);
    forget();
    return 1;
  } catch (std::exception const& e) {
    set_err(errbuf, errlen, e.what());
  } catch (...) {
    set_err(errbuf, errlen, "unknown C++ exception");
  }
  return -1;
}

void pdl_edgellm_sched_cancel(pdl_edgellm_sched* s, int64_t id) {
  if (!s) return;
  std::lock_guard<std::mutex> lk(s->mtx);
  auto it = s->active.find(id);
  if (it == s->active.end()) return;
  it->second->handle.cancel();
  s->active.erase(it);
}

int pdl_edgellm_sched_status(
    pdl_edgellm_sched* s, char** out, size_t* out_len, char* errbuf, size_t errlen) {
  try {
    auto const st = s->engine->status();
    auto const m  = s->engine->metrics();
    auto const p  = s->engine->resolvedPolicy();
    json j = {
      { "serving", st.serving },
      { "max_batch_size", s->batch },
      { "queued", s->engine->queued() },
      { "running", s->engine->resident() },
      { "completed", m.completed },
      { "cancelled", m.cancelled },
      { "failed", m.failed },
      { "refused", m.refused },
      { "chunked_prompts", p.compactExecution },
    };
    if (!st.unavailableReason.empty())        j["reason"] = st.unavailableReason;
    if (!st.compactUnavailableReason.empty()) j["chunked_prompts_reason"] = st.compactUnavailableReason;
    if (auto c = s->engine->contextCacheMetrics()) {
      j["reuse"] = {
        { "requests", c->admittedSequences }, { "hits", c->hitSequences },
        { "matched_tokens", c->matchedTokens }, { "reused_tokens", c->reusedTokens },
        { "records", c->currentRecords }, { "evicted_records", c->evictedRecords },
        { "snapshots_free", c->recurrentSnapshots.free }, { "snapshots", c->recurrentSnapshots.capacity },
        { "pages_free", c->baseKvPages.free }, { "pages", c->baseKvPages.capacity },
      };
    }
    *out = copy_out(j, out_len);
    return 1;
  } catch (std::exception const& e) {
    set_err(errbuf, errlen, e.what());
  } catch (...) {
    set_err(errbuf, errlen, "unknown C++ exception");
  }
  return -1;
}

} // extern "C"

#else // Edge-LLM older than 0.12

#include <cstdio>
struct pdl_edgellm_sched {};
static void unsupported(char* buf, size_t len) {
  if (buf && len) std::snprintf(buf, len, "built with a TensorRT Edge-LLM older than 0.12, which has no request engine");
}
extern "C" {
pdl_edgellm_sched* pdl_edgellm_sched_create(const char*, size_t, char* e, size_t n) { unsupported(e, n); return nullptr; }
void pdl_edgellm_sched_free(pdl_edgellm_sched*) {}
int64_t pdl_edgellm_sched_submit(pdl_edgellm_sched*, const char*, size_t, int* b, char* e, size_t n) { *b = 0; unsupported(e, n); return 0; }
int pdl_edgellm_sched_next(pdl_edgellm_sched*, int64_t, int, char**, size_t*, char* e, size_t n) { unsupported(e, n); return -1; }
void pdl_edgellm_sched_cancel(pdl_edgellm_sched*, int64_t) {}
int pdl_edgellm_sched_status(pdl_edgellm_sched*, char**, size_t*, char* e, size_t n) { unsupported(e, n); return -1; }
}
#endif
