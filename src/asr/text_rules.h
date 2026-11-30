// Text rules: regular-expression replacements applied to the recognized text, in list order.
// Ported from CapsWriter-Offline (github.com/HaujetZhao/CapsWriter-Offline, MIT, Copyright (c) 2026 Haujet Zhao):
// core/client/hotword/hot_rule.py (RuleCorrector). Patterns run on PCRE2 with Python re semantics for \w and \s.
#pragma once

#ifndef PCRE2_CODE_UNIT_WIDTH
#define PCRE2_CODE_UNIT_WIDTH 8
#endif
#include <pcre2.h>

#include <cstddef>
#include <memory>
#include <string>
#include <vector>

namespace mintbot::asr {

class TextRules {
public:
    // "pattern = replacement" per line (one space each side of '='); lines that are empty or start with '#'
    // are skipped. A repeated pattern takes the later replacement and keeps its first position.
    size_t parse(const std::string& text) {
        rules_.clear();
        size_t a = 0;
        while (a <= text.size()) {
            size_t e = text.find_first_of("\r\n", a);
            const std::string line = text.substr(a, e == std::string::npos ? std::string::npos : e - a);
            add_line(line);
            if (e == std::string::npos) break;
            a = e + (text[e] == '\r' && e + 1 < text.size() && text[e + 1] == '\n' ? 2 : 1);
        }
        return rules_.size();
    }

    size_t size() const { return rules_.size(); }

    // Each rule replaces every match in turn (re.sub); rules that do not compile or fail are skipped.
    std::string apply(const std::string& text) const {
        if (text.empty() || rules_.empty()) return text;
        std::string result = text;
        for (const Rule& r : rules_) {
            if (!r.code) continue;
            std::string out;
            if (substitute(r, result, out)) result = std::move(out);
        }
        return result;
    }

private:
    struct Rule {
        std::string pattern, replacement;
        std::shared_ptr<pcre2_code> code;  // null: does not compile
        uint32_t groups = 0;
    };

    void add_line(const std::string& line) {
        if (line.empty() || line[0] == '#') return;
        static const std::string sep = " = ";
        const size_t p = line.find(sep);
        if (p == std::string::npos || line.find(sep, p + sep.size()) != std::string::npos) return;
        const std::string pattern = strip(line.substr(0, p));
        std::string replacement = strip(line.substr(p + sep.size()));
        for (size_t pos = 0; (pos = replacement.find("\\s", pos)) != std::string::npos;) {
            replacement.replace(pos, 2, " ");
            pos += 1;
        }
        for (Rule& r : rules_)
            if (r.pattern == pattern) {
                r.replacement = replacement;
                return;
            }
        Rule r;
        r.pattern = pattern;
        r.replacement = replacement;
        int err = 0;
        PCRE2_SIZE off = 0;
        pcre2_code* c = pcre2_compile((PCRE2_SPTR)pattern.data(), pattern.size(), PCRE2_UTF | PCRE2_UCP, &err, &off, nullptr);
        if (c) {
            r.code.reset(c, pcre2_code_free);
            pcre2_pattern_info(c, PCRE2_INFO_CAPTURECOUNT, &r.groups);
        }
        rules_.push_back(std::move(r));
    }

    // re.sub(pattern, replacement, s): false if the rule fails (bad group reference, match error)
    static bool substitute(const Rule& r, const std::string& s, std::string& out) {
        std::unique_ptr<pcre2_match_data, decltype(&pcre2_match_data_free)> md(
            pcre2_match_data_create_from_pattern(r.code.get(), nullptr), pcre2_match_data_free);
        if (!md) return false;
        PCRE2_SIZE pos = 0, last = 0;
        bool after_empty = false;  // an empty match at `pos` may not be found again
        while (pos <= s.size()) {
            const int rc = pcre2_match(r.code.get(), (PCRE2_SPTR)s.data(), s.size(), pos,
                                       after_empty ? PCRE2_NOTEMPTY_ATSTART : 0, md.get(), nullptr);
            if (rc == PCRE2_ERROR_NOMATCH) break;
            if (rc < 0) return false;
            const PCRE2_SIZE* ov = pcre2_get_ovector_pointer(md.get());
            out.append(s, last, ov[0] - last);
            if (!expand(r, s, ov, (uint32_t)rc, out)) return false;
            last = ov[1];
            after_empty = ov[0] == ov[1];
            pos = ov[1];
        }
        out.append(s, last, std::string::npos);
        return true;
    }

    // The replacement as Python's re.sub reads it: \1-\99 and \g<n> are groups; \n, \t and \\ escapes;
    // everything else is literal.
    static bool expand(const Rule& r, const std::string& s, const PCRE2_SIZE* ov, uint32_t rc, std::string& out) {
        const std::string& t = r.replacement;
        auto group = [&](uint32_t g) {
            if (g > r.groups) return false;
            if (g < rc && ov[2 * g] != PCRE2_UNSET) out.append(s, ov[2 * g], ov[2 * g + 1] - ov[2 * g]);
            return true;
        };
        for (size_t i = 0; i < t.size(); i++) {
            const char c = t[i];
            if (c != '\\' || i + 1 == t.size()) {
                out += c;
                continue;
            }
            const char d = t[i + 1];
            if (d >= '1' && d <= '9') {
                uint32_t g = (uint32_t)(d - '0');
                i++;
                if (i + 1 < t.size() && t[i + 1] >= '0' && t[i + 1] <= '9') g = g * 10 + (uint32_t)(t[++i] - '0');
                if (!group(g)) return false;
            } else if (d == 'g' && i + 2 < t.size() && t[i + 2] == '<') {
                const size_t close = t.find('>', i + 3);
                const std::string num = close == std::string::npos ? "" : t.substr(i + 3, close - i - 3);
                if (num.empty() || num.size() > 9 || num.find_first_not_of("0123456789") != std::string::npos) {
                    out += c;
                    continue;
                }
                if (!group((uint32_t)std::stoul(num))) return false;
                i = close;
            } else if (d == 'n') {
                out += '\n';
                i++;
            } else if (d == 't') {
                out += '\t';
                i++;
            } else if (d == '\\') {
                out += '\\';
                i++;
            } else {
                out += c;
            }
        }
        return true;
    }

    // str.strip(): leading and trailing characters of Python's \s
    static std::string strip(const std::string& s) {
        static const char* const spaces[] = {"\t", "\n", "\v", "\f", "\r", "\x1c", "\x1d", "\x1e", "\x1f", " ",
                                             "\xc2\x85", "\xc2\xa0", "\xe1\x9a\x80", "\xe2\x80\x80", "\xe2\x80\x81",
                                             "\xe2\x80\x82", "\xe2\x80\x83", "\xe2\x80\x84", "\xe2\x80\x85",
                                             "\xe2\x80\x86", "\xe2\x80\x87", "\xe2\x80\x88", "\xe2\x80\x89",
                                             "\xe2\x80\x8a", "\xe2\x80\xa8", "\xe2\x80\xa9", "\xe2\x80\xaf",
                                             "\xe2\x81\x9f", "\xe3\x80\x80"};
        auto space_at = [&](size_t i, bool back) -> size_t {
            for (const char* sp : spaces) {
                const size_t n = std::char_traits<char>::length(sp);
                if (back ? (i >= n && s.compare(i - n, n, sp) == 0) : s.compare(i, n, sp) == 0) return n;
            }
            return 0;
        };
        size_t a = 0, b = s.size();
        for (size_t n; a < b && (n = space_at(a, false)) > 0;) a += n;
        for (size_t n; b > a && (n = space_at(b, true)) > 0;) b -= n;
        return s.substr(a, b - a);
    }

    std::vector<Rule> rules_;
};

}  // namespace mintbot::asr
