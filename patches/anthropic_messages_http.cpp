// Native Anthropic Messages API (/v1/messages) handler for chonkengine-serve.
// Supports non-streaming and SSE streaming, system prompts, base64 images,
// thinking/reasoning blocks, tools (input_schema), tool_use/tool_result multi-turn,
// and strict tool_choice (auto | any | none | tool).
#include "serve/http_server.h"

#include "serve/http_transport.h"
#include "serve/openai_common.h"
#include "serve/request.h"
#include "serve/request_json.h"

#include <nlohmann/json.hpp>
#include <spdlog/spdlog.h>

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <exception>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace chonkengine::serve {
namespace {

using Json = nlohmann::json;

ApiError make_ant_error(int status, const std::string& type, const std::string& message) {
    ApiError e;
    e.status  = status;
    e.type    = type;
    e.message = message;
    return e;
}

void write_anthropic_error(httplib::Response& res, const ApiError& error) {
    res.status = error.status;
    Json body  = {
        {"type", "error"},
        {"error", {{"type", error.type}, {"message", error.message}}},
    };
    res.set_content(body.dump(), "application/json");
}

std::string ant_sse(const std::string& event, const Json& payload) {
    return "event: " + event + "\ndata: " + payload.dump() + "\n\n";
}

std::string map_stop_reason(const GenerationOutcome& outcome) {
    if (!outcome.tool_calls.empty()) { return "tool_use"; }
    switch (outcome.finish_reason) {
        case chonkengine::FinishReason::OutputLimit:
        case chonkengine::FinishReason::StopString: return "stop_sequence";
        default: return "end_turn";
    }
}

struct AnthropicRequest {
    std::string model;
    bool stream = false;
    GenerationRequest generation;
};

AnthropicRequest parse_anthropic_request(const Json& body, const RequestLimits& limits) {
    if (!body.is_object()) {
        throw ApiException(make_ant_error(400, "invalid_request_error", "request body must be JSON object"));
    }
    AnthropicRequest req;
    req.model  = body.value("model", std::string());
    req.stream = body.contains("stream") && body.at("stream").is_boolean() && body.at("stream").get<bool>();

    if (body.contains("max_tokens") && body.at("max_tokens").is_number_integer()) {
        req.generation.max_tokens = std::max(1, body.at("max_tokens").get<int>());
    } else {
        req.generation.max_tokens = limits.default_max_tokens;
    }

    // Sampling
    if (body.contains("temperature") && body.at("temperature").is_number()) {
        req.generation.sampling.temperature = body.at("temperature").get<double>();
    }
    if (body.contains("top_p") && body.at("top_p").is_number()) {
        req.generation.sampling.top_p = body.at("top_p").get<double>();
    }
    if (body.contains("top_k") && body.at("top_k").is_number_integer()) {
        req.generation.sampling.top_k = body.at("top_k").get<int>();
    }
    if (body.contains("stop_sequences") && body.at("stop_sequences").is_array()) {
        for (const Json& s : body.at("stop_sequences")) {
            if (s.is_string() && !s.get<std::string>().empty()) {
                req.generation.stop_strings.push_back(s.get<std::string>());
            }
        }
    }

    // Thinking / reasoning_effort (Mistral 5 Nano supports low/high/max)
    if (body.contains("thinking") && body.at("thinking").is_object()) {
        const Json& th = body.at("thinking");
        const std::string ttype = th.value("type", std::string("enabled"));
        if (ttype == "disabled") {
            req.generation.reasoning_effort = chonkengine::ReasoningEffort::Low;
        } else {
            req.generation.enable_thinking = true;
            req.generation.reasoning_effort = chonkengine::ReasoningEffort::High;
            if (th.contains("budget_tokens") && th.at("budget_tokens").is_number_integer()) {
                int bt = th.at("budget_tokens").get<int>();
                if (bt > 0) req.generation.thinking_budget = static_cast<std::uint32_t>(bt);
            }
        }
    } else {
        req.generation.reasoning_effort = chonkengine::ReasoningEffort::Low;
    }

    // System prompt (string or content block array)
    if (body.contains("system") && !body.at("system").is_null()) {
        ChatTurn sys;
        sys.role = ChatRole::System;
        const Json& sv = body.at("system");
        if (sv.is_string()) {
            sys.content.push_back(ContentPart{.text = sv.get<std::string>(), .type_raw = "text"});
        } else if (sv.is_array()) {
            for (const Json& b : sv) {
                if (b.is_object() && b.contains("text") && b.at("text").is_string()) {
                    sys.content.push_back(ContentPart{.text = b.at("text").get<std::string>(), .type_raw = "text"});
                }
            }
        }
        if (!sys.content.empty()) req.generation.messages.push_back(std::move(sys));
    }

    // Messages
    if (!body.contains("messages") || !body.at("messages").is_array()) {
        throw ApiException(make_ant_error(400, "invalid_request_error", "messages must be an array"));
    }
    for (const Json& m : body.at("messages")) {
        if (!m.is_object()) continue;
        const std::string role = m.value("role", std::string("user"));
        const Json& content    = m.contains("content") ? m.at("content") : Json("");

        if (role == "assistant") {
            ChatTurn turn;
            turn.role = ChatRole::Assistant;
            if (content.is_string()) {
                turn.content.push_back(ContentPart{.text = content.get<std::string>(), .type_raw = "text"});
            } else if (content.is_array()) {
                for (const Json& b : content) {
                    if (!b.is_object()) continue;
                    const std::string bt = b.value("type", std::string());
                    if (bt == "text" && b.contains("text") && b.at("text").is_string()) {
                        turn.content.push_back(ContentPart{.text = b.at("text").get<std::string>(), .type_raw = "text"});
                    } else if (bt == "thinking" && b.contains("thinking") && b.at("thinking").is_string()) {
                        turn.reasoning_content += b.at("thinking").get<std::string>();
                    } else if (bt == "tool_use") {
                        ToolCall tc;
                        tc.id             = b.value("id", std::string("toolu_0"));
                        tc.name           = b.value("name", std::string());
                        tc.arguments_json = b.contains("input") ? b.at("input").dump() : "{}";
                        turn.tool_calls.push_back(std::move(tc));
                    }
                }
            }
            req.generation.messages.push_back(std::move(turn));
        } else {
            // User turn may contain plain content and/or tool_result blocks (which map to ChatRole::Tool)
            if (content.is_string()) {
                ChatTurn turn;
                turn.role = ChatRole::User;
                turn.content.push_back(ContentPart{.text = content.get<std::string>(), .type_raw = "text"});
                req.generation.messages.push_back(std::move(turn));
            } else if (content.is_array()) {
                ChatTurn user_turn;
                user_turn.role = ChatRole::User;
                auto flush_user = [&]() {
                    if (!user_turn.content.empty()) {
                        req.generation.messages.push_back(std::move(user_turn));
                        user_turn      = ChatTurn{};
                        user_turn.role = ChatRole::User;
                    }
                };
                for (const Json& b : content) {
                    if (!b.is_object()) continue;
                    const std::string bt = b.value("type", std::string());
                    if (bt == "tool_result") {
                        flush_user();
                        ChatTurn tt;
                        tt.role         = ChatRole::Tool;
                        tt.tool_call_id = b.value("tool_use_id", std::string());
                        if (b.contains("content")) {
                            const Json& tc = b.at("content");
                            if (tc.is_string()) {
                                tt.content.push_back(ContentPart{.text = tc.get<std::string>(), .type_raw = "text"});
                            } else if (tc.is_array()) {
                                for (const Json& sub : tc) {
                                    if (sub.is_object() && sub.contains("text") && sub.at("text").is_string()) {
                                        tt.content.push_back(ContentPart{.text = sub.at("text").get<std::string>(), .type_raw = "text"});
                                    }
                                }
                            }
                        }
                        if (tt.content.empty()) {
                            tt.content.push_back(ContentPart{.text = "", .type_raw = "text"});
                        }
                        req.generation.messages.push_back(std::move(tt));
                    } else if (bt == "text" && b.contains("text") && b.at("text").is_string()) {
                        user_turn.content.push_back(ContentPart{.text = b.at("text").get<std::string>(), .type_raw = "text"});
                    } else if (bt == "image" && b.contains("source") && b.at("source").is_object()) {
                        const Json& src = b.at("source");
                        ContentPart p;
                        p.is_image = true;
                        p.type_raw = "image_url";
                        if (src.value("type", std::string()) == "base64") {
                            const std::string mt   = src.value("media_type", std::string("image/png"));
                            const std::string data = src.value("data", std::string());
                            p.image_url            = "data:" + mt + ";base64," + data;
                        } else if (src.contains("url") && src.at("url").is_string()) {
                            p.image_url = src.at("url").get<std::string>();
                        }
                        if (!p.image_url.empty()) user_turn.content.push_back(std::move(p));
                    }
                }
                flush_user();
            }
        }
    }

    // Tools
    if (body.contains("tools") && body.at("tools").is_array()) {
        for (const Json& t : body.at("tools")) {
            if (!t.is_object() || !t.contains("name") || !t.at("name").is_string()) continue;
            ToolDefinition td;
            td.name        = t.at("name").get<std::string>();
            td.description = t.value("description", std::string());
            if (t.contains("input_schema") && t.at("input_schema").is_object()) {
                td.input_schema_json = t.at("input_schema").dump();
            } else {
                td.input_schema_json = Json{{"type", "object"}, {"properties", Json::object()}}.dump();
            }
            req.generation.tools.push_back(std::move(td));
        }
    }

    // tool_choice (auto | any | none | tool)
    if (body.contains("tool_choice") && body.at("tool_choice").is_object()) {
        const Json& tc      = body.at("tool_choice");
        const std::string t = tc.value("type", std::string("auto"));
        if (t == "none") {
            req.generation.tool_choice.mode = ToolChoiceMode::None;
            req.generation.tools.clear();
        } else if (t == "any") {
            req.generation.tool_choice.mode = ToolChoiceMode::Required;
        } else if (t == "tool" && tc.contains("name") && tc.at("name").is_string()) {
            const std::string name = tc.at("name").get<std::string>();
            std::erase_if(req.generation.tools,
                          [&](const ToolDefinition& d) { return d.name != name; });
            req.generation.tool_choice.mode                 = ToolChoiceMode::Required;
            req.generation.tool_choice.forced_function_name = name;
        } else {
            req.generation.tool_choice.mode = ToolChoiceMode::Auto;
        }
    }

    return req;
}

Json build_anthropic_response(const std::string& msg_id, const std::string& model,
                              const GenerationOutcome& outcome) {
    Json content = Json::array();
    if (!outcome.reasoning.empty()) {
        content.push_back(Json{{"type", "thinking"}, {"thinking", outcome.reasoning}});
    }
    if (!outcome.text.empty() || outcome.tool_calls.empty()) {
        content.push_back(Json{{"type", "text"}, {"text", outcome.text}});
    }
    for (std::size_t i = 0; i < outcome.tool_calls.size(); ++i) {
        const auto& tc = outcome.tool_calls[i];
        Json input     = Json::object();
        try {
            input = Json::parse(tc.arguments_json);
        } catch (...) {
            input = Json{{"raw", tc.arguments_json}};
        }
        const std::string tid = "toolu_" + msg_id + "_" + std::to_string(i);
        content.push_back(Json{
            {"type", "tool_use"},
            {"id", tid},
            {"name", tc.name},
            {"input", input},
        });
    }
    return Json{
        {"id", msg_id},
        {"type", "message"},
        {"role", "assistant"},
        {"model", model},
        {"content", content},
        {"stop_reason", map_stop_reason(outcome)},
        {"stop_sequence", outcome.matched_stop_string ? Json(*outcome.matched_stop_string) : Json(nullptr)},
        {"usage",
         {{"input_tokens", outcome.prompt_tokens},
          {"output_tokens", outcome.completion_tokens}}},
    };
}

} // namespace

void HttpServer::handle_anthropic_messages(const httplib::Request& req, httplib::Response& res) {
    auto ingress = service_ != nullptr ? service_->begin_ingress()
                                       : GenerationService::IngressGuard{};
    AnthropicRequest request;
    try {
        RequestLimits limits;
        limits.default_max_tokens = options_.default_max_tokens;
        request                   = parse_anthropic_request(parse_json_body(req), limits);
        if (request.model.empty()) request.model = options_.model_id;
    } catch (const ApiException& e) {
        write_anthropic_error(res, e.error());
        return;
    }

    const std::uint64_t req_id = ++request_seq_;
    const std::string msg_id   = "msg_" + std::to_string(req_id);
    PreparedRequest prepared;
    try {
        const chonkengine::GenerationObservationOptions obs{.phase_timings = true};
        prepared = service_->prepare(request.generation,
                                     request.stream ? GenerationConsumerMode::Streaming
                                                    : GenerationConsumerMode::Aggregate,
                                     obs, [&req] { return client_disconnected(req); }, &ingress);
    } catch (const ApiException& e) {
        write_anthropic_error(res, e.error());
        return;
    } catch (const std::exception& e) {
        write_anthropic_error(res, make_ant_error(500, "api_error", e.what()));
        return;
    }
    ingress.release();

    auto lifecycle = std::make_shared<RequestLifecycle>(
        *this, req_id,
        "anthropic stream=" + std::string(request.stream ? "true" : "false") +
            " prompt_tokens=" + std::to_string(prepared.prompt_tokens));
    request.generation.messages.clear();

    if (!request.stream) {
        try {
            GenerationOutcome outcome =
                service_->run(prepared, nullptr, [&req] { return client_disconnected(req); });
            lifecycle->done(outcome);
            set_owned_json_content(res, build_anthropic_response(msg_id, request.model, outcome).dump(),
                                   prepared.lifetime);
        } catch (const ApiException& e) {
            lifecycle->failure(e.error().message);
            write_anthropic_error(res, e.error());
        } catch (const std::exception& e) {
            lifecycle->failure(e.what());
            write_anthropic_error(res, make_ant_error(500, "api_error", e.what()));
        }
        return;
    }

    auto stream      = std::make_shared<HttpGenerationStream>(std::move(prepared));
    std::string mdl  = request.model;
    int prompt_toks  = stream->prepared.prompt_tokens;

    prepare_sse_response(res);
    res.set_chunked_content_provider(
        "text/event-stream",
        [this, stream, lifecycle, msg_id, mdl, prompt_toks](std::size_t, httplib::DataSink& sink) -> bool {
            if (stream->started.exchange(true, std::memory_order_acq_rel)) {
                sink.done();
                return true;
            }
            SseTransport transport(sink, stream->cancelled);
            int block_idx      = -1;
            int active_kind    = 0; // 0=none, 1=thinking, 2=text

            auto close_block = [&]() {
                if (active_kind != 0) {
                    transport.write(ant_sse("content_block_stop", {{"type", "content_block_stop"}, {"index", block_idx}}));
                    active_kind = 0;
                }
            };

            try {
                transport.write(ant_sse("message_start", {
                    {"type", "message_start"},
                    {"message", {
                        {"id", msg_id},
                        {"type", "message"},
                        {"role", "assistant"},
                        {"model", mdl},
                        {"content", Json::array()},
                        {"stop_reason", nullptr},
                        {"stop_sequence", nullptr},
                        {"usage", {{"input_tokens", prompt_toks}, {"output_tokens", 0}}},
                    }},
                }));

                StreamSink out;
                out.on_reasoning = [&](const std::string& delta) {
                    if (delta.empty()) return;
                    if (active_kind != 1) {
                        close_block();
                        ++block_idx;
                        active_kind = 1;
                        transport.write(ant_sse("content_block_start", {
                            {"type", "content_block_start"},
                            {"index", block_idx},
                            {"content_block", {{"type", "thinking"}, {"thinking", ""}}},
                        }));
                    }
                    transport.write(ant_sse("content_block_delta", {
                        {"type", "content_block_delta"},
                        {"index", block_idx},
                        {"delta", {{"type", "thinking_delta"}, {"thinking", delta}}},
                    }));
                };
                out.on_content = [&](const std::string& delta) {
                    if (delta.empty()) return;
                    if (active_kind != 2) {
                        close_block();
                        ++block_idx;
                        active_kind = 2;
                        transport.write(ant_sse("content_block_start", {
                            {"type", "content_block_start"},
                            {"index", block_idx},
                            {"content_block", {{"type", "text"}, {"text", ""}}},
                        }));
                    }
                    transport.write(ant_sse("content_block_delta", {
                        {"type", "content_block_delta"},
                        {"index", block_idx},
                        {"delta", {{"type", "text_delta"}, {"text", delta}}},
                    }));
                };
                out.is_cancelled = [&] { return transport.poll(); };

                GenerationOutcome outcome = service_->run(stream->prepared, &out);
                lifecycle->done(outcome);

                close_block();
                for (std::size_t i = 0; i < outcome.tool_calls.size(); ++i) {
                    const auto& tc        = outcome.tool_calls[i];
                    const std::string tid = "toolu_" + msg_id + "_" + std::to_string(i);
                    ++block_idx;
                    transport.write(ant_sse("content_block_start", {
                        {"type", "content_block_start"},
                        {"index", block_idx},
                        {"content_block", {{"type", "tool_use"}, {"id", tid}, {"name", tc.name}, {"input", Json::object()}}},
                    }));
                    transport.write(ant_sse("content_block_delta", {
                        {"type", "content_block_delta"},
                        {"index", block_idx},
                        {"delta", {{"type", "input_json_delta"}, {"partial_json", tc.arguments_json}}},
                    }));
                    transport.write(ant_sse("content_block_stop", {{"type", "content_block_stop"}, {"index", block_idx}}));
                }

                transport.write(ant_sse("message_delta", {
                    {"type", "message_delta"},
                    {"delta", {
                        {"stop_reason", map_stop_reason(outcome)},
                        {"stop_sequence", outcome.matched_stop_string ? Json(*outcome.matched_stop_string) : Json(nullptr)},
                    }},
                    {"usage", {{"output_tokens", outcome.completion_tokens}}},
                }));
                transport.write(ant_sse("message_stop", {{"type", "message_stop"}}));
                sink.done();
                return true;
            } catch (const ClientDisconnected&) {
                lifecycle->failure("client disconnected");
                return false;
            } catch (const std::exception& e) {
                lifecycle->failure(e.what());
                try {
                    transport.write(ant_sse("error", {
                        {"type", "error"},
                        {"error", {{"type", "api_error"}, {"message", e.what()}}},
                    }));
                    sink.done();
                } catch (...) {}
                return false;
            }
        },
        [stream, lifecycle](bool successful) {
            stream->cancelled.store(true, std::memory_order_release);
            if (!successful || !stream->started.load(std::memory_order_acquire)) {
                lifecycle->failure("client disconnected");
            }
        });
}

} // namespace chonkengine::serve
