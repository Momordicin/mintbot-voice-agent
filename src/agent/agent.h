// Always-on voice agent engine: capture -> VAD -> ASR -> speaker gate, published as JSON events;
// and speech playback on the default output device.
#pragma once

#include "agent/event_hub.h"
#include "pipeline/pipeline.h"
#include "spk/speaker_gate.h"

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace mintbot::agent {

struct AgentOptions {
    pipeline::PipelineOptions pipe;
    std::string source = "mic";     // "mic" or "wav:<path>"
    double replay_speed = 1.0;
    int max_queue_ms = 10000;       // the oldest audio is dropped beyond this backlog
    int watchdog_ms = 3000;         // restart the source after this long without audio
    int restart_backoff_ms = 2000;
    std::string record_path;        // raw (pre-APM) input as a 16 kHz WAV
    bool raw_capture = true;        // WASAPI raw processing mode where the endpoint supports it (no audio enhancements)
    std::string speaker_model;      // empty: no speaker gate
    spk::SpeakerGateOptions speaker;
    int early_asr_ms = 200;         // run scoring + ASR after this much silence; 0 = off
    int vad_block_ms = 50;
    bool speaker_observe = false;   // testing: transcribe every utterance, only report the decision
    std::string hotwords_path;      // hotword list (asr/hotwords.h format) loaded at start
    std::string recognition_hotwords_path;  // recognition hotword list (asr/radar.h) loaded at start
    std::string text_rules_path;    // text rules (asr/text_rules.h) loaded at start
    std::string wake_name;          // utterances calling it are published as `command`
};

class Agent {
public:
    explicit Agent(EventHub& hub);
    ~Agent();
    Agent(const Agent&) = delete;
    Agent& operator=(const Agent&) = delete;

    bool load(const std::string& vad_gguf, const std::string& asr_gguf, const AgentOptions& opts, std::string* error);

    bool start_listening(int device, std::string* error);  // device -1: system default
    void stop_listening();  // finishes the open utterance

    std::string status_json();
    spk::SpeakerGate* speaker();  // nullptr without a speaker gate
    // Reads the list at `path` (empty: the last one) and makes `role` the current character

    bool reload_hotwords(const std::string& path, const std::string& role, std::string* reply);
    std::string hotwords_json();
    // Read the list at `path` (empty: the last one); a missing file is an empty list
    bool reload_recognition_hotwords(const std::string& path, std::string* reply);
    std::string recognition_hotwords_json();  // {"path", "entries"}
    bool reload_text_rules(const std::string& path, std::string* reply);
    std::string text_rules_json();  // {"path", "entries"}

    // Queues a clip of s16 mono samples at `rate` Hz for playback; returns its id (see Player)
    uint64_t play(int rate, std::vector<int16_t> pcm);
    void stop_playback();
    std::string playback_json();  // {"playing", "queued"}
    void shutdown();  // also stops playback and releases the output device

private:
    struct Impl;
    std::unique_ptr<Impl> p_;
};

}  // namespace mintbot::agent
