// Minimal GGUF v3 reader over a read-only memory map (Windows).
#pragma once

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

#include <memory>
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>

#include "kernels.h"

struct TypeInfo { int blck; int bytes; const char * name; };

inline TypeInfo gtype_info(uint32_t t) {
    switch (t) {
        case T_F32:     return {1, 4, "F32"};
        case T_F16:     return {1, 2, "F16"};
        case T_BF16:    return {1, 2, "BF16"};
        case T_Q4_0:    return {32, 18, "Q4_0"};
        case T_Q4_1:    return {32, 20, "Q4_1"};
        case T_Q5_0:    return {32, 22, "Q5_0"};
        case T_Q5_1:    return {32, 24, "Q5_1"};
        case T_Q8_0:    return {32, 34, "Q8_0"};
        case T_Q8_1:    return {32, 36, "Q8_1"};
        case T_Q2_K:    return {256, 84, "Q2_K"};
        case T_Q3_K:    return {256, 110, "Q3_K"};
        case T_Q4_K:    return {256, 144, "Q4_K"};
        case T_Q5_K:    return {256, 176, "Q5_K"};
        case T_Q6_K:    return {256, 210, "Q6_K"};
        case T_IQ2_XXS: return {256, 66, "IQ2_XXS"};
        case T_IQ2_XS:  return {256, 74, "IQ2_XS"};
        case T_IQ2_S:   return {256, 82, "IQ2_S"};
        case T_IQ3_XXS: return {256, 98, "IQ3_XXS"};
        case T_IQ3_S:   return {256, 110, "IQ3_S"};
        case T_IQ1_S:   return {256, 50, "IQ1_S"};
        case T_IQ1_M:   return {256, 56, "IQ1_M"};
        case T_IQ4_NL:  return {32, 18, "IQ4_NL"};
        case T_IQ4_XS:  return {256, 136, "IQ4_XS"};
        default:        return {0, 0, "?"};
    }
}

struct GTensor {
    std::string name;
    uint32_t    type = 0;
    int         nd = 0;
    int64_t     ne[4] = {1, 1, 1, 1};
    uint64_t    off = 0;
    const uint8_t * data = nullptr;
    size_t      nbytes = 0;
    size_t      row_bytes = 0;   // bytes of one ne0 row
};

struct GValue {
    uint32_t type = 0;
    int64_t  i = 0;
    double   f = 0;
    std::string s;
    std::vector<int64_t> ai;
    std::vector<double>  af;
    bool is_array = false;
};

class GGUF {
public:
    std::map<std::string, GTensor> tensors;
    std::map<std::string, GValue>  kv;
    std::string path;

    explicit GGUF(const std::string & p) : path(p) {
        hf_ = CreateFileA(p.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
        if (hf_ == INVALID_HANDLE_VALUE) throw std::runtime_error("cannot open " + p);
        LARGE_INTEGER sz;
        GetFileSizeEx(hf_, &sz);
        size_ = (size_t) sz.QuadPart;
        hm_ = CreateFileMappingA(hf_, nullptr, PAGE_READONLY, 0, 0, nullptr);
        if (!hm_) throw std::runtime_error("cannot map " + p);
        base_ = (const uint8_t *) MapViewOfFile(hm_, FILE_MAP_READ, 0, 0, 0);
        if (!base_) throw std::runtime_error("cannot view " + p);
        parse();
    }
    ~GGUF() {
        if (base_) UnmapViewOfFile(base_);
        if (hm_) CloseHandle(hm_);
        if (hf_ != INVALID_HANDLE_VALUE) CloseHandle(hf_);
    }
    GGUF(const GGUF &) = delete;
    GGUF & operator=(const GGUF &) = delete;

    const GTensor * find(const std::string & n) const {
        auto it = tensors.find(n);
        return it == tensors.end() ? nullptr : &it->second;
    }
    int64_t geti(const std::string & k, int64_t def = -1) const {
        auto it = kv.find(k);
        return it == kv.end() ? def : it->second.i;
    }
    double getf(const std::string & k, double def = 0) const {
        auto it = kv.find(k);
        return it == kv.end() ? def : it->second.f;
    }
    std::vector<int64_t> getai(const std::string & k) const {
        auto it = kv.find(k);
        return it == kv.end() ? std::vector<int64_t>{} : it->second.ai;
    }

private:
    HANDLE hf_ = INVALID_HANDLE_VALUE, hm_ = nullptr;
    const uint8_t * base_ = nullptr;

public:
    // read [off, off+n) of the file with ReadFile (sequential, no page faults on the mapping)
    bool read_range(uint64_t off, void * dst, uint64_t n) const {
        HANDLE h = CreateFileA(path.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING, FILE_FLAG_SEQUENTIAL_SCAN, nullptr);
        if (h == INVALID_HANDLE_VALUE) return false;
        LARGE_INTEGER li;
        li.QuadPart = (LONGLONG) off;
        bool ok = SetFilePointerEx(h, li, nullptr, FILE_BEGIN) != 0;
        uint8_t * d = (uint8_t *) dst;
        while (ok && n > 0) {
            DWORD want = (DWORD) std::min<uint64_t>(n, 64ull << 20), got = 0;
            ok = ReadFile(h, d, want, &got, nullptr) && got == want;
            d += got;
            n -= got;
        }
        CloseHandle(h);
        return ok;
    }
    uint64_t file_offset(const uint8_t * p) const { return (uint64_t) (p - base_); }

private:
    size_t size_ = 0, p_ = 0;

    template <class T> T rd() {
        if (p_ + sizeof(T) > size_) throw std::runtime_error("gguf: truncated");
        T v;
        memcpy(&v, base_ + p_, sizeof(T));
        p_ += sizeof(T);
        return v;
    }
    std::string rds() {
        uint64_t n = rd<uint64_t>();
        std::string s((const char *) base_ + p_, (size_t) n);
        p_ += (size_t) n;
        return s;
    }
    void scalar(uint32_t t, GValue & v, bool arr) {
        int64_t i = 0; double f = 0; bool isf = false;
        switch (t) {
            case 0: i = rd<uint8_t>(); break;
            case 1: i = rd<int8_t>(); break;
            case 2: i = rd<uint16_t>(); break;
            case 3: i = rd<int16_t>(); break;
            case 4: i = rd<uint32_t>(); break;
            case 5: i = rd<int32_t>(); break;
            case 6: f = rd<float>(); isf = true; break;
            case 7: i = rd<uint8_t>(); break;
            case 8: { std::string s = rds(); if (!arr) v.s = s; return; }
            case 10: i = (int64_t) rd<uint64_t>(); break;
            case 11: i = rd<int64_t>(); break;
            case 12: f = rd<double>(); isf = true; break;
            default: throw std::runtime_error("gguf: bad kv type");
        }
        if (isf) i = (int64_t) f; else f = (double) i;
        if (arr) { v.ai.push_back(i); v.af.push_back(f); } else { v.i = i; v.f = f; }
    }
    void parse() {
        if (rd<uint32_t>() != 0x46554747u) throw std::runtime_error("not a gguf: " + path);
        uint32_t ver = rd<uint32_t>();
        if (ver < 2) throw std::runtime_error("gguf version too old");
        uint64_t nt = rd<uint64_t>();
        uint64_t nkv = rd<uint64_t>();
        for (uint64_t i = 0; i < nkv; ++i) {
            std::string k = rds();
            GValue v;
            v.type = rd<uint32_t>();
            if (v.type == 9) {
                v.is_array = true;
                uint32_t et = rd<uint32_t>();
                uint64_t n = rd<uint64_t>();
                for (uint64_t j = 0; j < n; ++j) scalar(et, v, true);
            } else {
                scalar(v.type, v, false);
            }
            kv[k] = std::move(v);
        }
        std::vector<GTensor> tl;
        for (uint64_t i = 0; i < nt; ++i) {
            GTensor t;
            t.name = rds();
            t.nd = (int) rd<uint32_t>();
            for (int d = 0; d < t.nd; ++d) t.ne[d] = rd<int64_t>();
            t.type = rd<uint32_t>();
            t.off = rd<uint64_t>();
            TypeInfo ti = gtype_info(t.type);
            if (!ti.blck) throw std::runtime_error("gguf: unsupported type in " + t.name);
            t.row_bytes = (size_t) (t.ne[0] / ti.blck) * ti.bytes;
            t.nbytes = t.row_bytes * (size_t) (t.ne[1] * t.ne[2] * t.ne[3]);
            tl.push_back(std::move(t));
        }
        int64_t align = geti("general.alignment", 32);
        size_t data0 = (p_ + align - 1) / align * align;
        for (auto & t : tl) {
            t.data = base_ + data0 + t.off;
            if (data0 + t.off + t.nbytes > size_) throw std::runtime_error("gguf: tensor past end: " + t.name);
            tensors[t.name] = t;
        }
    }
};
