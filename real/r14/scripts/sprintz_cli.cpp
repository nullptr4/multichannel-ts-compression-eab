// Official dblalock/sprintz 16-bit C++ evaluation & bit-exact verification harness for R14.
// Calls official APIs in sprintz.h / sprintz_delta.h directly with zero algorithm modification.
// Verifies bit-exact round-trip from an isolated compressed buffer with dual tail-poisoning (0x00 and 0xFF)
// to detect any off-by-one byte truncation from int16_t* pointer subtraction in upstream Sprintz.

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <random>
#include <string>
#include <vector>

#include "sprintz.h"
#include "sprintz_delta.h"

struct EvalResult {
    int64_t api_ret_elems;
    int64_t api_bytes;       // 2 * api_ret_elems
    int64_t exact_bytes;     // exact bytes needed so both 0x00 and 0xFF tail-poison decode bit-exactly
    int ok_api_bytes;        // 1 if 2 * api_ret_elems alone decodes identically under both 0x00 & 0xFF tails
    int ok_exact_bytes;      // 1 if exact_bytes decodes identically under both 0x00 & 0xFF tails
    int64_t header_bytes;
    double enc_ms;
    double dec_ms;
};

using CompFn = int64_t (*)(const uint16_t*, uint32_t, int16_t*, uint16_t, bool);
using DecompFn = int64_t (*)(const int16_t*, uint16_t*);

static bool verify_from_truncated(
    DecompFn decomp_fn,
    const uint8_t* comp_bytes,
    size_t n_keep_bytes,
    const uint16_t* orig,
    size_t n_elems,
    std::vector<uint8_t>& iso_buf,
    std::vector<uint16_t>& out_buf,
    double* out_dec_ms
) {
    const size_t slack = 128; // safe AVX2 over-read slack outside compressed payload
    iso_buf.resize(n_keep_bytes + slack);
    out_buf.resize(n_elems + 64);

    for (uint8_t poison : {uint8_t(0x00), uint8_t(0xFF)}) {
        std::memcpy(iso_buf.data(), comp_bytes, n_keep_bytes);
        std::memset(iso_buf.data() + n_keep_bytes, poison, slack);
        std::memset(out_buf.data(), 0xA5, out_buf.size() * sizeof(uint16_t));

        auto t0 = std::chrono::steady_clock::now();
        int64_t dec_elems = decomp_fn(reinterpret_cast<const int16_t*>(iso_buf.data()), out_buf.data());
        auto t1 = std::chrono::steady_clock::now();
        if (poison == 0x00 && out_dec_ms) {
            *out_dec_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        }
        if (dec_elems != static_cast<int64_t>(n_elems)) {
            return false;
        }
        if (std::memcmp(orig, out_buf.data(), n_elems * sizeof(uint16_t)) != 0) {
            return false;
        }
    }
    return true;
}

static EvalResult run_one(
    CompFn comp_fn,
    DecompFn decomp_fn,
    int64_t header_bytes,
    const uint16_t* src,
    uint32_t n_elems,
    uint16_t ndims
) {
    // Generous output buffer (2x input + 4096 bytes)
    size_t max_bytes = static_cast<size_t>(n_elems) * 4 + 4096;
    std::vector<uint8_t> comp_buf(max_bytes, 0x55);
    std::vector<uint8_t> iso_buf;
    std::vector<uint16_t> out_buf;

    auto t0 = std::chrono::steady_clock::now();
    int64_t ret_elems = comp_fn(src, n_elems, reinterpret_cast<int16_t*>(comp_buf.data()), ndims, true);
    auto t1 = std::chrono::steady_clock::now();
    double enc_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

    EvalResult r{};
    r.api_ret_elems = ret_elems;
    r.api_bytes = ret_elems * 2;
    r.header_bytes = header_bytes;
    r.enc_ms = enc_ms;
    r.dec_ms = 0.0;
    r.ok_api_bytes = 0;
    r.ok_exact_bytes = 0;
    r.exact_bytes = -1;

    if (ret_elems <= 0 || static_cast<size_t>(r.api_bytes) + 16 > max_bytes) {
        return r;
    }

    // Test exact api_bytes (2 * ret_elems)
    double dec_ms = 0.0;
    if (verify_from_truncated(decomp_fn, comp_buf.data(), static_cast<size_t>(r.api_bytes), src, n_elems, iso_buf, out_buf, &dec_ms)) {
        r.ok_api_bytes = 1;
        // Also check if api_bytes - 1 suffices (only possible if api_bytes rounded up, never expected for floor div)
        r.exact_bytes = r.api_bytes;
        r.ok_exact_bytes = 1;
        r.dec_ms = dec_ms;
    } else if (verify_from_truncated(decomp_fn, comp_buf.data(), static_cast<size_t>(r.api_bytes + 1), src, n_elems, iso_buf, out_buf, &dec_ms)) {
        // Upstream int16_t* pointer subtraction truncated an odd byte count (2k+1 -> 2k)
        r.ok_api_bytes = 0;
        r.exact_bytes = r.api_bytes + 1;
        r.ok_exact_bytes = 1;
        r.dec_ms = dec_ms;
    } else {
        // Check if more bytes needed (e.g., debug diagnosis)
        for (int64_t extra = 2; extra <= 16; extra++) {
            if (verify_from_truncated(decomp_fn, comp_buf.data(), static_cast<size_t>(r.api_bytes + extra), src, n_elems, iso_buf, out_buf, &dec_ms)) {
                r.exact_bytes = r.api_bytes + extra;
                r.ok_exact_bytes = 1;
                r.dec_ms = dec_ms;
                break;
            }
        }
    }
    return r;
}

static int run_selftest() {
    std::mt19937 rng(42);
    std::uniform_int_distribution<int> dist_full(-32768, 32767);
    std::uniform_int_distribution<int> dist_small(-15, 15);

    struct CodecSpec {
        const char* name;
        CompFn comp;
        DecompFn decomp;
        int64_t hdr;
    };
    CodecSpec codecs[] = {
        {"sprintz_delta_16b", sprintz_compress_delta_16b, sprintz_decompress_delta_16b, 8},
        {"sprintz_xff_16b", sprintz_compress_xff_16b, sprintz_decompress_xff_16b, 8},
        {"sprintz_delta_norle_16b", compress_rowmajor_delta_16b, decompress_rowmajor_delta_16b, 6},
    };

    const uint32_t T = 4096;
    int total_cases = 0;
    int failed_cases = 0;
    int odd_trunc_cases = 0;

    for (uint16_t ndims : {uint16_t(1), uint16_t(2), uint16_t(3)}) {
        uint32_t n = T * ndims;
        std::vector<std::pair<std::string, std::vector<int16_t>>> cases;

        cases.push_back({"zeros", std::vector<int16_t>(n, 0)});
        cases.push_back({"const_neg1234", std::vector<int16_t>(n, -1234)});
        cases.push_back({"const_min_i16", std::vector<int16_t>(n, -32768)});
        cases.push_back({"const_max_i16", std::vector<int16_t>(n, 32767)});

        std::vector<int16_t> alt(n);
        for (uint32_t i = 0; i < n; i++) alt[i] = (i % 2 == 0) ? int16_t(-32768) : int16_t(32767);
        cases.push_back({"alt_minmax_i16", alt});

        std::vector<int16_t> ramp(n);
        for (uint32_t t = 0; t < T; t++)
            for (uint16_t c = 0; c < ndims; c++)
                ramp[t * ndims + c] = static_cast<int16_t>(-10000 + int(t) * (c + 1));
        cases.push_back({"linear_ramp", ramp});

        std::vector<int16_t> rw(n);
        for (uint16_t c = 0; c < ndims; c++) rw[c] = int16_t(-500 * (c + 1));
        for (uint32_t t = 1; t < T; t++)
            for (uint16_t c = 0; c < ndims; c++)
                rw[t * ndims + c] = static_cast<int16_t>(rw[(t - 1) * ndims + c] + dist_small(rng));
        cases.push_back({"random_walk_signed", rw});

        std::vector<int16_t> full_rand(n);
        for (uint32_t i = 0; i < n; i++) full_rand[i] = static_cast<int16_t>(dist_full(rng));
        cases.push_back({"full_rand_i16", full_rand});

        // Sparse zeros with bursts (like UCI 235)
        std::vector<int16_t> sparse(n, 0);
        for (uint32_t t = 500; t < 620; t++)
            for (uint16_t c = 0; c < ndims; c++)
                sparse[t * ndims + c] = static_cast<int16_t>((t - 500) % 38);
        cases.push_back({"sparse_burst", sparse});

        for (auto& kv : cases) {
            const uint16_t* uptr = reinterpret_cast<const uint16_t*>(kv.second.data());
            for (auto& cs : codecs) {
                total_cases++;
                EvalResult r = run_one(cs.comp, cs.decomp, cs.hdr, uptr, n, ndims);
                if (!r.ok_exact_bytes) {
                    failed_cases++;
                    std::printf("[FAIL] ndims=%u case=%s codec=%s api_bytes=%lld exact=%lld\n",
                                ndims, kv.first.c_str(), cs.name, (long long)r.api_bytes, (long long)r.exact_bytes);
                } else if (!r.ok_api_bytes) {
                    odd_trunc_cases++;
                    std::printf("[ODD_TRUNC] ndims=%u case=%s codec=%s api_bytes=%lld exact_bytes=%lld (+%lld B)\n",
                                ndims, kv.first.c_str(), cs.name, (long long)r.api_bytes, (long long)r.exact_bytes,
                                (long long)(r.exact_bytes - r.api_bytes));
                }
            }
        }
    }

    std::printf("[SELFTEST] total=%d failed=%d odd_trunc_detected=%d\n", total_cases, failed_cases, odd_trunc_cases);
    return failed_cases == 0 ? 0 : 1;
}

static int run_eval(const std::string& bin_path, uint16_t ndims, uint32_t T, uint32_t n_blocks, const std::string& out_csv) {
    uint32_t n_elems = T * ndims;
    size_t block_bytes = static_cast<size_t>(n_elems) * sizeof(int16_t);
    std::ifstream ifs(bin_path, std::ios::binary);
    if (!ifs) {
        std::fprintf(stderr, "ERROR: cannot open %s\n", bin_path.c_str());
        return 2;
    }

    std::ofstream ofs(out_csv);
    if (!ofs) {
        std::fprintf(stderr, "ERROR: cannot open %s\n", out_csv.c_str());
        return 3;
    }
    ofs << "block_idx,codec,repr,ndims,T,raw_bytes,header_bytes,api_ret_elems,api_bytes,exact_bytes,ok_api_bytes,ok_exact_bytes,enc_ms,dec_ms\n";

    struct CodecSpec {
        const char* name;
        CompFn comp;
        DecompFn decomp;
        int64_t hdr;
    };
    CodecSpec codecs[] = {
        {"sprintz_delta_16b", sprintz_compress_delta_16b, sprintz_decompress_delta_16b, 8},
        {"sprintz_xff_16b", sprintz_compress_xff_16b, sprintz_decompress_xff_16b, 8},
        {"sprintz_delta_norle_16b", compress_rowmajor_delta_16b, decompress_rowmajor_delta_16b, 6},
    };

    std::vector<int16_t> blk_i16(n_elems);
    std::vector<uint16_t> blk_off(n_elems);
    int total_fail = 0;

    for (uint32_t b = 0; b < n_blocks; b++) {
        ifs.read(reinterpret_cast<char*>(blk_i16.data()), block_bytes);
        if (static_cast<size_t>(ifs.gcount()) != block_bytes) {
            std::fprintf(stderr, "ERROR: short read at block %u\n", b);
            return 4;
        }
        const uint16_t* u_twos = reinterpret_cast<const uint16_t*>(blk_i16.data());
        for (uint32_t i = 0; i < n_elems; i++) {
            blk_off[i] = static_cast<uint16_t>(u_twos[i] ^ uint16_t(0x8000));
        }

        for (auto& cs : codecs) {
            // Repr 1: direct two's complement cast (int16 -> uint16)
            EvalResult r1 = run_one(cs.comp, cs.decomp, cs.hdr, u_twos, n_elems, ndims);
            if (!r1.ok_exact_bytes) total_fail++;
            ofs << b << "," << cs.name << ",twos_comp," << ndims << "," << T << "," << block_bytes << ","
                << r1.header_bytes << "," << r1.api_ret_elems << "," << r1.api_bytes << "," << r1.exact_bytes << ","
                << r1.ok_api_bytes << "," << r1.ok_exact_bytes << "," << r1.enc_ms << "," << r1.dec_ms << "\n";

            // Repr 2: bijective offset-binary (int16 + 32768 -> uint16 in [0, 65535])
            EvalResult r2 = run_one(cs.comp, cs.decomp, cs.hdr, blk_off.data(), n_elems, ndims);
            if (!r2.ok_exact_bytes) total_fail++;
            ofs << b << "," << cs.name << ",offset_u16," << ndims << "," << T << "," << block_bytes << ","
                << r2.header_bytes << "," << r2.api_ret_elems << "," << r2.api_bytes << "," << r2.exact_bytes << ","
                << r2.ok_api_bytes << "," << r2.ok_exact_bytes << "," << r2.enc_ms << "," << r2.dec_ms << "\n";
        }
    }
    ofs.close();
    std::printf("[EVAL] %s: blocks=%u ndims=%u T=%u total_fail=%d -> %s\n",
                bin_path.c_str(), n_blocks, ndims, T, total_fail, out_csv.c_str());
    return total_fail == 0 ? 0 : 5;
}

int main(int argc, char** argv) {
    if (argc >= 2 && std::string(argv[1]) == "selftest") {
        return run_selftest();
    }
    if (argc == 7 && std::string(argv[1]) == "eval") {
        return run_eval(argv[2], static_cast<uint16_t>(std::stoi(argv[3])),
                        static_cast<uint32_t>(std::stoul(argv[4])),
                        static_cast<uint32_t>(std::stoul(argv[5])),
                        argv[6]);
    }
    std::fprintf(stderr, "Usage:\n  %s selftest\n  %s eval <bin_path> <ndims> <T> <n_blocks> <out_csv>\n", argv[0], argv[0]);
    return 1;
}
