// Recognition hotwords: listed words found among the CTC top-k candidates are forced into the greedy output.
// Ported from CapsWriter-Offline (github.com/HaujetZhao/CapsWriter-Offline, MIT, Copyright (c) 2026 Haujet Zhao):
// core/server/engines/sensevoice_onnx/inference/radar.py (HotwordRadar) and the list reading of
// core/server/worker/model_loader.py. The merge into the greedy tokens (integrator.py) is in sensevoice.cpp.
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <map>
#include <string>
#include <utility>
#include <vector>

namespace mintbot::asr {

struct RadarHit {
    std::string text;            // the hotword as listed
    int start_frame = 0;
    int end_frame = 0;
    double prob = 0;             // average candidate probability along the path
    bool leading_space = false;  // its first piece starts a word (SentencePiece U+2581)
};

class HotwordRadar {
public:
    static constexpr int kTopK = 10;
    static constexpr int kMaxLookahead = 15;

    // Lower-cased pieces with U+2581 and surrounding whitespace removed, as radar.py's vocab_lower.
    void set_vocab(const std::vector<std::string>& pieces) {
        vocab_lower_.assign(pieces.size(), std::string());
        boundary_.assign(pieces.size(), false);
        static const std::string sp = "\xe2\x96\x81";
        for (size_t i = 0; i < pieces.size(); i++) {
            std::string s = pieces[i];
            boundary_[i] = s.compare(0, sp.size(), sp) == 0;
            for (char& c : s)
                if (c >= 'A' && c <= 'Z') c = (char)(c - 'A' + 'a');
            for (size_t pos; (pos = s.find(sp)) != std::string::npos;) s.erase(pos, sp.size());
            vocab_lower_[i] = strip(s);
        }
    }

    // One hotword per line; blank lines and lines starting with '#' (after trimming) are skipped.
    size_t parse(const std::string& text) {
        words_.clear();
        clean_len_.clear();
        nodes_.assign(1, Node());
        size_t a = 0;
        while (a <= text.size()) {
            size_t e = text.find_first_of("\r\n", a);
            std::string line = strip(text.substr(a, e == std::string::npos ? std::string::npos : e - a));
            if (!line.empty() && line[0] != '#') words_.push_back(line);
            if (e == std::string::npos) break;
            a = e + (text[e] == '\r' && e + 1 < text.size() && text[e + 1] == '\n' ? 2 : 1);
        }
        for (size_t idx = 0; idx < words_.size(); idx++) {
            std::vector<uint32_t> clean;
            const std::string& w = words_[idx];
            for (size_t i = 0; i < w.size();) {
                size_t len;
                uint32_t cp = decode(w, i, len);
                i += len;
                if (is_punct(cp) || is_space(cp)) continue;
                if (cp >= 'A' && cp <= 'Z') cp = cp - 'A' + 'a';
                clean.push_back(cp);
            }
            clean_len_.push_back(clean.size());
            if (clean.empty()) continue;
            int node = 0;
            for (uint32_t cp : clean) node = child_or_add(node, cp);
            nodes_[node].words.push_back((int)idx);
        }
        return words_.size();
    }

    size_t size() const { return words_.size(); }
    bool empty() const { return words_.empty(); }

    // ids / probs: n_frames x kTopK, best first, so ids[t * kTopK] is the greedy token of frame t.
    std::vector<RadarHit> scan(const std::vector<int>& ids, const std::vector<float>& probs, int n_frames, int blank) const {
        Scan s{*this, ids, probs, n_frames, blank, {}};
        std::vector<Found> hits;
        for (int t = 0; t < n_frames; t++) {
            if (s.top1(t) == blank) continue;
            std::vector<const std::string*> seen;
            for (int k = 0; k < kTopK; k++) {
                const int tid = ids[(size_t)t * kTopK + k];
                const std::string& tc = lower(tid);
                if (tc.empty()) continue;
                if (std::any_of(seen.begin(), seen.end(), [&](const std::string* x) { return *x == tc; })) continue;
                seen.push_back(&tc);
                int node = walk(0, tc);
                if (node < 0) continue;
                s.memo.clear();
                const float p_start = probs[(size_t)t * kTopK + k];
                const bool has_boundary = tid >= 0 && (size_t)tid < boundary_.size() && boundary_[tid];
                for (const Suffix& sr : s.search(t, node)) {
                    Found h;
                    h.word = sr.word;
                    h.start_frame = t;
                    h.end_frame = sr.end_frame;
                    h.prob = (sr.prob_sum + p_start) / (sr.count + 1);
                    h.frames.reserve(sr.frames.size() + 1);
                    h.frames.push_back(t);
                    h.frames.insert(h.frames.end(), sr.frames.begin(), sr.frames.end());
                    h.has_boundary = has_boundary;
                    hits.push_back(std::move(h));
                }
            }
        }
        return post_process(hits, s);
    }

private:
    struct Node {
        std::map<uint32_t, int> children;
        std::vector<int> words;  // hotwords ending here
    };
    struct Suffix {
        int word = 0;
        int end_frame = 0;
        double prob_sum = 0;
        int count = 0;
        std::vector<int> frames;
    };
    struct Found {
        int word = 0, start_frame = 0, end_frame = 0;
        double prob = 0;
        std::vector<int> frames;
        bool has_boundary = false;
        int nb_greedy = 0, b_greedy = 0;
    };

    struct Scan {
        const HotwordRadar& r;
        const std::vector<int>& ids;
        const std::vector<float>& probs;
        int T, blank;
        std::map<std::pair<int, int>, std::vector<Suffix>> memo;  // (frame, Trie node) of one start

        int top1(int f) const { return ids[(size_t)f * kTopK]; }

        // radar.py _dfs_trie.search: the best path from (f_prev, node) to each hotword below node.
        const std::vector<Suffix>& search(int f_prev, int node) {
            auto it = memo.find({f_prev, node});
            if (it != memo.end()) return it->second;
            std::vector<Suffix> best;
            for (int w : r.nodes_[node].words) put(best, Suffix{w, f_prev, 0.0, 0, {}});
            const int search_end = std::min(f_prev + 1 + kMaxLookahead, T);
            for (int f = f_prev + 1; f < search_end; f++) {
                if (f > f_prev + 1 && top1(f - 1) != blank) break;
                for (int k = 0; k < kTopK; k++) {
                    const std::string& tc = r.lower(ids[(size_t)f * kTopK + k]);
                    if (tc.empty()) continue;
                    const int next = r.walk(node, tc);
                    if (next < 0) continue;
                    const std::vector<Suffix>& sub = search(f, next);
                    if (sub.empty()) continue;
                    const double p_curr = probs[(size_t)f * kTopK + k];
                    for (const Suffix& sr : sub) {
                        const double new_sum = sr.prob_sum + p_curr;
                        const int new_count = sr.count + 1;
                        const double avg = new_sum / new_count;
                        Suffix* cur = find(best, sr.word);
                        if (!cur || avg > cur->prob_sum / std::max(1, cur->count)) {
                            Suffix n{sr.word, sr.end_frame, new_sum, new_count, {}};
                            n.frames.reserve(sr.frames.size() + 1);
                            n.frames.push_back(f);
                            n.frames.insert(n.frames.end(), sr.frames.begin(), sr.frames.end());
                            put(best, std::move(n));
                        }
                    }
                }
            }
            return memo.emplace(std::make_pair(f_prev, node), std::move(best)).first->second;
        }

        // A dict keyed by hotword: insertion order kept, a replaced entry stays in place.
        static Suffix* find(std::vector<Suffix>& v, int w) {
            for (Suffix& s : v)
                if (s.word == w) return &s;
            return nullptr;
        }
        static void put(std::vector<Suffix>& v, Suffix s) {
            if (Suffix* cur = find(v, s.word)) *cur = std::move(s);
            else v.push_back(std::move(s));
        }
    };

    // radar.py _post_process
    std::vector<RadarHit> post_process(std::vector<Found>& hits, const Scan& s) const {
        std::vector<Found> filtered;
        for (Found& h : hits) {
            int nb = 0;
            for (int f : h.frames)
                if (s.top1(f) != s.blank) nb++;
            if (nb >= 2) {
                h.nb_greedy = nb;
                h.b_greedy = (int)h.frames.size() - nb;
                filtered.push_back(std::move(h));
            }
        }
        std::vector<RadarHit> out;
        if (filtered.empty()) return out;
        std::stable_sort(filtered.begin(), filtered.end(),
                         [](const Found& a, const Found& b) { return a.start_frame < b.start_frame; });
        std::vector<const Found*> selected;
        size_t i = 0;
        while (i < filtered.size()) {
            const Found* best = &filtered[i];
            size_t j = i + 1;
            while (j < filtered.size() && filtered[j].start_frame <= best->end_frame) {
                const Found* c = &filtered[j];
                if (c->nb_greedy > best->nb_greedy) {
                    best = c;
                } else if (c->nb_greedy == best->nb_greedy) {
                    if (c->b_greedy < best->b_greedy) {
                        best = c;
                    } else if (c->b_greedy == best->b_greedy) {
                        const size_t len_c = clean_len_[c->word], len_b = clean_len_[best->word];
                        if (len_c > len_b) best = c;
                        else if (len_c == len_b && c->prob > best->prob) best = c;
                    }
                }
                j++;
            }
            selected.push_back(best);
            i = j;
        }
        for (const Found* h : selected)
            out.push_back(RadarHit{words_[h->word], h->start_frame, h->end_frame, h->prob, h->has_boundary});
        return out;
    }

    const std::string& lower(int id) const {
        static const std::string none;
        return id >= 0 && (size_t)id < vocab_lower_.size() ? vocab_lower_[id] : none;
    }

    // node reached by consuming every character of s from `node`, or -1
    int walk(int node, const std::string& s) const {
        for (size_t i = 0; i < s.size();) {
            size_t len;
            const uint32_t cp = decode(s, i, len);
            i += len;
            auto it = nodes_[node].children.find(cp);
            if (it == nodes_[node].children.end()) return -1;
            node = it->second;
        }
        return node;
    }

    int child_or_add(int node, uint32_t cp) {
        auto it = nodes_[node].children.find(cp);
        if (it != nodes_[node].children.end()) return it->second;
        const int n = (int)nodes_.size();
        nodes_[node].children[cp] = n;
        nodes_.push_back(Node());
        return n;
    }

    static uint32_t decode(const std::string& s, size_t i, size_t& len) {
        const unsigned char c = (unsigned char)s[i];
        int n = c < 0x80 ? 1 : (c >> 5) == 6 ? 2 : (c >> 4) == 14 ? 3 : (c >> 3) == 30 ? 4 : 1;
        if (i + n > s.size()) n = 1;
        uint32_t cp = n == 1 ? c : c & (0x7f >> n);
        for (int k = 1; k < n; k++) cp = (cp << 6) | ((unsigned char)s[i + k] & 0x3f);
        len = (size_t)n;
        return cp;
    }

    // Python's \s (str.isspace)
    static bool is_space(uint32_t cp) {
        return (cp >= 0x09 && cp <= 0x0d) || (cp >= 0x1c && cp <= 0x20) || cp == 0x85 || cp == 0xa0 || cp == 0x1680 ||
               (cp >= 0x2000 && cp <= 0x200a) || cp == 0x2028 || cp == 0x2029 || cp == 0x202f || cp == 0x205f ||
               cp == 0x3000;
    }

    // Stands in for Python's [^\w\s]: ASCII other than letters, digits and '_', and the general / CJK /
    // full-width punctuation blocks.
    static bool is_punct(uint32_t cp) {
        if (cp < 0x80)
            return !((cp >= 'a' && cp <= 'z') || (cp >= 'A' && cp <= 'Z') || (cp >= '0' && cp <= '9') || cp == '_');
        return (cp >= 0x2000 && cp <= 0x206f) || (cp >= 0x3000 && cp <= 0x303f) || (cp >= 0xff00 && cp <= 0xff0f) ||
               (cp >= 0xff1a && cp <= 0xff20) || (cp >= 0xff3b && cp <= 0xff40) || (cp >= 0xff5b && cp <= 0xff65);
    }

    // str.strip(): leading and trailing \s
    static std::string strip(const std::string& s) {
        size_t a = 0, b = s.size();
        while (a < b) {
            size_t len;
            if (!is_space(decode(s, a, len))) break;
            a += len;
        }
        while (b > a) {
            size_t start = b - 1;
            while (start > a && ((unsigned char)s[start] & 0xc0) == 0x80) start--;
            size_t len;
            if (!is_space(decode(s, start, len))) break;
            b = start;
        }
        return s.substr(a, b - a);
    }

    std::vector<std::string> vocab_lower_;
    std::vector<bool> boundary_;
    std::vector<std::string> words_;
    std::vector<size_t> clean_len_;
    std::vector<Node> nodes_ = std::vector<Node>(1);
};

}  // namespace mintbot::asr
