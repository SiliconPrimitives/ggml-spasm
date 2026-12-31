// Fast deep-context (e.g. 64K / 128K / 256K) llama-bench-equivalent harness using
// real finite KV state expansion via llama_state_seq_{get,set}_data().
//
// Prefills a small real seed (4096 tokens by default so SWA<=2048 caches shift cleanly,
// or 2048 for smaller depths), expands all full-attention KV sections to the target depth,
// shifts SWA and recurrent cell positions to match, restores the full live KV cache into
// GPU memory, and times pp2048 and tg128 at the target depth.
#include "llama.h"
#include "ggml.h"
#include "ggml-backend.h"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <dirent.h>
#include <fcntl.h>
#include <unistd.h>
#include <stdexcept>
#include <string>
#include <vector>

static double now_s(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + ts.tv_nsec * 1e-9;
}

static bool read_amdgpu_temp_c(double & temp_c) {
    DIR * dir = opendir("/sys/class/hwmon");
    if (!dir) return false;
    bool found = false;
    struct dirent * ent;
    while ((ent = readdir(dir)) != nullptr) {
        if (strncmp(ent->d_name, "hwmon", 5) != 0) continue;
        std::string base = std::string("/sys/class/hwmon/") + ent->d_name;
        FILE * fn = std::fopen((base + "/name").c_str(), "r");
        if (!fn) continue;
        char buf[64] = {0};
        bool is_amd = (std::fgets(buf, sizeof(buf), fn) != nullptr && strncmp(buf, "amdgpu", 6) == 0);
        std::fclose(fn);
        if (!is_amd) continue;
        FILE * ft = std::fopen((base + "/temp1_input").c_str(), "r");
        if (!ft) continue;
        long mc = 0;
        if (std::fscanf(ft, "%ld", &mc) == 1 && mc > 0) {
            temp_c = mc / 1000.0;
            found = true;
        }
        std::fclose(ft);
        if (found) break;
    }
    closedir(dir);
    return found;
}

static void cooldown_if_configured(const char * label) {
    const char * s_target = std::getenv("BENCH_DEEP_CTX_COOL_TEMP");
    if (!s_target || !s_target[0]) return;
    double target_c = std::atof(s_target);
    if (target_c <= 0.0) return;
    const char * s_fb = std::getenv("BENCH_DEEP_CTX_COOL_FALLBACK");
    const char * s_to = std::getenv("BENCH_DEEP_CTX_COOL_TIMEOUT");
    double fallback_s = (s_fb && s_fb[0]) ? std::atof(s_fb) : 30.0;
    double timeout_s  = (s_to && s_to[0]) ? std::atof(s_to) : 60.0;

    double t_c = 0.0;
    if (!read_amdgpu_temp_c(t_c)) {
        fprintf(stderr, "[cool:%s] temp unavailable, sleeping %.0fs\n", label, fallback_s);
        usleep((useconds_t)(fallback_s * 1e6));
        return;
    }
    if (t_c <= target_c) return;
    double t0 = now_s();
    while (t_c > target_c) {
        double elapsed = now_s() - t0;
        if (elapsed >= timeout_s) {
            fprintf(stderr, "[cool:%s] timeout %.1fs -> %.1fC\n", label, elapsed, t_c);
            return;
        }
        usleep(1000000);
        if (!read_amdgpu_temp_c(t_c)) {
            fprintf(stderr, "[cool:%s] temp read lost, sleeping %.0fs\n", label, fallback_s);
            usleep((useconds_t)(fallback_s * 1e6));
            return;
        }
    }
    fprintf(stderr, "[cool:%s] %.1fs -> %.1fC\n", label, now_s() - t0, t_c);
}

struct Reader {
    const uint8_t * p;
    size_t sz;
    size_t off = 0;
    template <typename T>
    T read() {
        if (off + sizeof(T) > sz) throw std::runtime_error("unexpected EOF in state");
        T v;
        std::memcpy(&v, p + off, sizeof(T));
        off += sizeof(T);
        return v;
    }
    const uint8_t * ptr(size_t n) {
        if (off + n > sz) throw std::runtime_error("unexpected EOF in state bytes");
        const uint8_t * r = p + off;
        off += n;
        return r;
    }
};

struct Writer {
    std::vector<uint8_t> buf;
    FILE * fp = nullptr;
    bool count_only = false;
    size_t total = 0;
    template <typename T>
    void write(const T & v) {
        total += sizeof(T);
        if (count_only) return;
        const uint8_t * b = reinterpret_cast<const uint8_t *>(&v);
        if (fp) {
            if (std::fwrite(b, 1, sizeof(T), fp) != sizeof(T)) {
                throw std::runtime_error("fwrite failed");
            }
            return;
        }
        buf.insert(buf.end(), b, b + sizeof(T));
    }
    void write_bytes(const uint8_t * b, size_t n) {
        total += n;
        if (count_only) return;
        if (fp) {
            if (n > 0 && std::fwrite(b, 1, n, fp) != n) {
                throw std::runtime_error("fwrite failed");
            }
            return;
        }
        buf.insert(buf.end(), b, b + n);
    }
};

// Expand any single-stream (seq_id=0) llama.cpp state (plain, ISWA, looped ISWA, hybrid, DSA+hybrid)
// of seed_n tokens to target_depth tokens by looping over every sub-memory section.
static void expand_kv_state_pass(const std::vector<uint8_t> & src, uint32_t seed_n, uint32_t target_depth, Writer & w) {
    if (target_depth % seed_n != 0) {
        throw std::runtime_error("target_depth must be a multiple of seed_n");
    }
    const uint32_t mult      = target_depth / seed_n;
    const int32_t  pos_shift = (int32_t)(target_depth - seed_n);

    Reader r { src.data(), src.size(), 0 };

    // Outer header: io_magic + seq_id (present in get_data/set_data, omitted in save_file/load_file)
    uint32_t magic  = r.read<uint32_t>();
    int32_t  seq_id = r.read<int32_t>();
    if (!w.fp) {
        w.write(magic);
        w.write(seq_id);
    }

    auto looks_like_kv_section = [&](size_t off) -> bool {
        if (off + 40 > r.sz) return false;
        uint32_t u0, u1, u2, nseq0;
        std::memcpy(&u0,    r.p + off + 0,  4);
        std::memcpy(&u1,    r.p + off + 4,  4);
        std::memcpy(&u2,    r.p + off + 8,  4);
        std::memcpy(&nseq0, r.p + off + 12, 4);
        if (u0 == 1 && u1 >= 2 && u1 <= seed_n && (int32_t)u2 >= 0 && nseq0 == 1) {
            int32_t pos0 = (int32_t)u2;
            int32_t s0_a = -1, p1_a = -1; uint32_t n1_a = 0;
            int32_t s0_b = -1, p1_b = -1; uint32_t n1_b = 0;
            std::memcpy(&s0_a, r.p + off + 16, 4);
            std::memcpy(&p1_a, r.p + off + 20, 4);
            std::memcpy(&n1_a, r.p + off + 24, 4);
            std::memcpy(&s0_b, r.p + off + 28, 4);
            std::memcpy(&p1_b, r.p + off + 32, 4);
            std::memcpy(&n1_b, r.p + off + 36, 4);
            if ((s0_a == 0 && p1_a == pos0 + 1 && n1_a == 1) ||
                (s0_b == 0 && p1_b == pos0 + 1 && n1_b == 1)) {
                return true;
            }
        }
        return false;
    };

    int sec_idx = 0;
    while (r.off < r.sz) {
        // Check for llama_memory_recurrent: cell_count(1), pos(seed_n - 1), n_seq_id(0), ...
        if (sec_idx > 0 && r.off + 12 <= r.sz) {
            uint32_t u0 = 0, u1 = 0, u2 = 0;
            std::memcpy(&u0, r.p + r.off + 0, 4);
            std::memcpy(&u1, r.p + r.off + 4, 4);
            std::memcpy(&u2, r.p + r.off + 8, 4);
            if (u0 == 1 && (int32_t)u1 == (int32_t)(seed_n - 1) && u2 == 0) {
                uint32_t rc = r.read<uint32_t>();
                int32_t  rp = r.read<int32_t>();
                w.write<uint32_t>(rc);
                w.write<int32_t>(rp + pos_shift);
                // Scan forward in case another kv section (e.g. Qwen4 MTP / mirrored cache) follows mem_recr
                size_t scan = r.off;
                while (scan + 40 <= r.sz && !looks_like_kv_section(scan)) {
                    scan++;
                }
                size_t copy_len = (scan + 40 <= r.sz) ? (scan - r.off) : (r.sz - r.off);
                w.write_bytes(r.ptr(copy_len), copy_len);
                if (!w.count_only) {
                    fprintf(stderr, "  [expand] sec=%d mem_recr pos=%d->%d copied=%zu off=%zu/%zu\n",
                            sec_idx, rp, rp + pos_shift, copy_len, r.off, r.sz);
                }
                sec_idx++;
                continue;
            }
        }

        // Standard llama_kv_cache section: n_stream, cell_count, meta, data
        uint32_t n_stream   = r.read<uint32_t>();
        uint32_t cell_count = r.read<uint32_t>();
        if (n_stream != 1) {
            fprintf(stderr, "ERROR: sec %d expected n_stream == 1, got %u at off=%zu/%zu\n",
                    sec_idx, n_stream, r.off - 8, r.sz);
            throw std::runtime_error("unexpected n_stream");
        }
        if (cell_count == 0) {
            w.write(n_stream);
            w.write(cell_count);
            sec_idx++;
            continue;
        }

        // Peek pos0 and auto-detect has_cell_ext (12 bytes: M-RoPE x, y, tok)
        int32_t pos0 = 0;
        std::memcpy(&pos0, r.p + r.off, 4);
        bool has_ext = false;
        if (cell_count >= 2 && r.off + 36 <= r.sz) {
            int32_t  p1_noext = 0, p1_ext = 0;
            uint32_t n1_noext = 0, n1_ext = 0;
            std::memcpy(&p1_noext, r.p + r.off + 12, 4);
            std::memcpy(&n1_noext, r.p + r.off + 16, 4);
            std::memcpy(&p1_ext,   r.p + r.off + 24, 4);
            std::memcpy(&n1_ext,   r.p + r.off + 28, 4);
            if (p1_ext == pos0 + 1 && n1_ext == 1 && !(p1_noext == pos0 + 1 && n1_noext == 1)) {
                has_ext = true;
            }
        }

        const bool is_full = (cell_count == seed_n && pos0 == 0);
        w.write(n_stream);
        w.write<uint32_t>(is_full ? target_depth : cell_count);

        std::vector<uint8_t> seed_exts;
        if (has_ext && is_full) seed_exts.resize((size_t)cell_count * 12);
        for (uint32_t i = 0; i < cell_count; ++i) {
            int32_t  pos  = r.read<int32_t>();
            uint32_t nseq = r.read<uint32_t>();
            if (nseq != 1) {
                fprintf(stderr, "ERROR: sec %d cell %u expected n_seq_id == 1, got %u\n", sec_idx, i, nseq);
                throw std::runtime_error("expected n_seq_id == 1");
            }
            const uint8_t * ep = has_ext ? r.ptr(12) : nullptr;
            int32_t sid = r.read<int32_t>();
            if (is_full) {
                if (has_ext) std::memcpy(seed_exts.data() + (size_t)i * 12, ep, 12);
            } else {
                w.write<int32_t>(pos + pos_shift);
                w.write<uint32_t>(nseq);
                if (has_ext) w.write_bytes(ep, 12);
                w.write<int32_t>(sid);
            }
        }
        if (is_full) {
            for (uint32_t i = 0; i < target_depth; ++i) {
                w.write<int32_t>((int32_t)i);
                w.write<uint32_t>(1);
                if (has_ext) w.write_bytes(seed_exts.data() + (size_t)(i % cell_count) * 12, 12);
                w.write<int32_t>(0);
            }
        }

        // Data header
        uint32_t v_trans = r.read<uint32_t>();
        uint32_t n_layer = r.read<uint32_t>();
        uint32_t n_rot_k = r.read<uint32_t>();
        uint32_t n_rot_v = r.read<uint32_t>();
        if (v_trans != 0) throw std::runtime_error("expected v_trans == 0 (use -fa on)");
        w.write(v_trans);
        w.write(n_layer);
        w.write(n_rot_k);
        w.write(n_rot_v);

        const uint32_t rep = is_full ? mult : 1;

        // K tensors (n_layer)
        for (uint32_t il = 0; il < n_layer; ++il) {
            int32_t  k_type     = r.read<int32_t>();
            uint64_t k_size_row = r.read<uint64_t>();
            size_t   chunk      = (size_t)cell_count * (size_t)k_size_row;
            const uint8_t * ptr = r.ptr(chunk);
            w.write(k_type);
            w.write(k_size_row);
            for (uint32_t m = 0; m < rep; ++m) {
                w.write_bytes(ptr, chunk);
            }
        }
        // V tensors (0..n_layer; omitted when v_stream == nullptr, e.g., Gemma-4 full-attn or DSA kv_lid)
        auto looks_like_next_section = [&](size_t off) -> bool {
            if (off + 12 > r.sz) return true;
            uint32_t u0, u1, u2;
            std::memcpy(&u0, r.p + off + 0, 4);
            std::memcpy(&u1, r.p + off + 4, 4);
            std::memcpy(&u2, r.p + off + 8, 4);
            if (u0 == 1 && (int32_t)u1 == (int32_t)(seed_n - 1) && u2 == 0) return true;
            return looks_like_kv_section(off);
        };
        uint32_t n_v_read = 0;
        for (uint32_t il = 0; il < n_layer; ++il) {
            if (r.off + sizeof(int32_t) + sizeof(uint64_t) > r.sz) break;
            if (looks_like_next_section(r.off)) break;
            int32_t  v_type     = r.read<int32_t>();
            uint64_t v_size_row = r.read<uint64_t>();
            size_t   chunk      = (size_t)cell_count * (size_t)v_size_row;
            const uint8_t * ptr = r.ptr(chunk);
            w.write(v_type);
            w.write(v_size_row);
            for (uint32_t m = 0; m < rep; ++m) {
                w.write_bytes(ptr, chunk);
            }
            n_v_read++;
        }
        if (!w.count_only) {
            fprintf(stderr, "  [expand] sec=%d is_full=%d cells=%u->%u pos0=%d ext=%d n_layer=%u n_v=%u off=%zu/%zu\n",
                    sec_idx, (int)is_full, cell_count, is_full ? target_depth : cell_count,
                    pos0, (int)has_ext, n_layer, n_v_read, r.off, r.sz);
        }
        sec_idx++;
    }
}

static std::vector<uint8_t> expand_kv_state(const std::vector<uint8_t> & src, uint32_t seed_n, uint32_t target_depth) {
    Writer w;
    w.count_only = true;
    expand_kv_state_pass(src, seed_n, target_depth, w);
    w.count_only = false;
    w.buf.reserve(w.total);
    w.total = 0;
    expand_kv_state_pass(src, seed_n, target_depth, w);
    return w.buf;
}

static enum ggml_type parse_single_kv_type(const char * s) {
    if (strcmp(s, "q8_0") == 0) return GGML_TYPE_Q8_0;
    if (strcmp(s, "q4_0") == 0) return GGML_TYPE_Q4_0;
    if (strcmp(s, "f16")  == 0) return GGML_TYPE_F16;
    fprintf(stderr, "Unknown KV type: %s (expected f16, q8_0, q4_0, k8v4, k4v4, or <tk>:<tv>)\n", s);
    std::exit(1);
}

static void parse_kv_types(const char * s, enum ggml_type * tk, enum ggml_type * tv) {
    if (strcmp(s, "k8v4") == 0) {
        *tk = GGML_TYPE_Q8_0;
        *tv = GGML_TYPE_Q4_0;
        return;
    }
    if (strcmp(s, "k4v4") == 0) {
        *tk = GGML_TYPE_Q4_0;
        *tv = GGML_TYPE_Q4_0;
        return;
    }
    const char * colon = strchr(s, ':');
    if (colon) {
        std::string ks(s, colon - s);
        std::string vs(colon + 1);
        *tk = parse_single_kv_type(ks.c_str());
        *tv = parse_single_kv_type(vs.c_str());
        return;
    }
    *tk = parse_single_kv_type(s);
    *tv = *tk;
}

static void run_prompt(llama_context * ctx, int n_tokens, int n_batch, int pos_start) {
    llama_batch batch = llama_batch_init(n_batch, 0, 1);
    int done = 0;
    while (done < n_tokens) {
        int cur = (n_tokens - done > n_batch) ? n_batch : (n_tokens - done);
        batch.n_tokens = cur;
        for (int i = 0; i < cur; ++i) {
            batch.token[i]     = (llama_token)(100 + ((pos_start + done + i) % 1000));
            batch.pos[i]       = pos_start + done + i;
            batch.n_seq_id[i]  = 1;
            batch.seq_id[i][0] = 0;
            batch.logits[i]    = (done + i == n_tokens - 1) ? 1 : 0;
        }
        if (llama_decode(ctx, batch) != 0) {
            fprintf(stderr, "ERROR: llama_decode failed at pos %d\n", pos_start + done);
            std::exit(1);
        }
        done += cur;
    }
    llama_synchronize(ctx);
    llama_batch_free(batch);
}

int main(int argc, char ** argv) {
    if (argc < 4) {
        fprintf(stderr,
                "Usage: %s <model.gguf> <f16|q8_0|k8v4|q4_0|tk:tv> <depth> [dev=auto] [reps=2] [n_pp=2048] [n_tg=128] [n_batch=2048] [n_ubatch=1024]\n",
                argv[0]);
        return 1;
    }
    const char * model_path = argv[1];
    const char * kv_str     = argv[2];
    const uint32_t depth    = (uint32_t)std::atoi(argv[3]);
    const char * dev_name   = (argc > 4) ? argv[4] : "auto";
    const int reps          = (argc > 5) ? std::atoi(argv[5]) : 2;
    const int n_pp          = (argc > 6) ? std::atoi(argv[6]) : 2048;
    const int n_tg          = (argc > 7) ? std::atoi(argv[7]) : 128;
    const int n_batch       = (argc > 8) ? std::atoi(argv[8]) : 2048;
    const int n_ubatch      = (argc > 9) ? std::atoi(argv[9]) : 1024;
    // Use 4096-token seed when depth is a multiple of 4096 so SWA<=2048 windows evict pos 0
    // and are never mistaken for full-context KV sections.
    const uint32_t seed_n   = (depth >= 8192 && depth % 4096 == 0) ? 4096u : 2048u;

    llama_log_set([](enum ggml_log_level lvl, const char * text, void *) {
        if (lvl >= GGML_LOG_LEVEL_ERROR || strstr(text, "MiB") != nullptr) fputs(text, stderr);
    }, nullptr);

#ifdef BACKEND_DIR
    ggml_backend_load_all_from_path(BACKEND_DIR);
#endif
    ggml_backend_load_all();
    const char * bp = std::getenv("GGML_BACKEND_PATH");
    if (bp && bp[0]) {
        ggml_backend_load(bp);
    }
    llama_backend_init();

    llama_model_params mparams = llama_model_default_params();
    mparams.n_gpu_layers = -1;
    mparams.split_mode   = LLAMA_SPLIT_MODE_LAYER;
    ggml_backend_dev_t devs[16] = { nullptr };
    if (strcmp(dev_name, "auto") != 0) {
        size_t ndev = 0;
        std::string s(dev_name);
        size_t pos = 0;
        while (pos <= s.size() && ndev + 1 < 16) {
            size_t comma = s.find(',', pos);
            std::string tok = (comma == std::string::npos) ? s.substr(pos) : s.substr(pos, comma - pos);
            if (!tok.empty()) {
                ggml_backend_dev_t d = ggml_backend_dev_by_name(tok.c_str());
                if (!d) {
                    fprintf(stderr, "Device %s not found\n", tok.c_str());
                    return 1;
                }
                devs[ndev++] = d;
            }
            if (comma == std::string::npos) break;
            pos = comma + 1;
        }
        devs[ndev] = nullptr;
        mparams.devices = devs;
    }

    llama_model * model = llama_model_load_from_file(model_path, mparams);
    if (!model) {
        fprintf(stderr, "Failed to load model\n");
        return 1;
    }

    llama_context_params cparams = llama_context_default_params();
    cparams.n_ctx           = depth + n_pp + n_tg + 256;
    cparams.n_batch         = n_batch;
    cparams.n_ubatch        = n_ubatch;
    cparams.swa_full        = false;
    cparams.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    parse_kv_types(kv_str, &cparams.type_k, &cparams.type_v);
    cparams.n_threads       = 8;
    cparams.n_threads_batch = 8;

    llama_context * ctx = llama_init_from_model(model, cparams);
    if (!ctx) {
        fprintf(stderr, "Failed to create context for depth=%u\n", depth);
        llama_model_free(model);
        return 1;
    }

    // 1. Seed real KV cache
    double t_seed0 = now_s();
    run_prompt(ctx, (int)seed_n, n_batch, 0);
    size_t seed_sz = llama_state_seq_get_size(ctx, 0);
    std::vector<uint8_t> seed_buf(seed_sz);
    size_t got = llama_state_seq_get_data(ctx, seed_buf.data(), seed_buf.size(), 0);
    if (got == 0) {
        fprintf(stderr, "llama_state_seq_get_data failed\n");
        return 1;
    }

    // 2. Expand to target depth
    const bool use_disk_state = (depth >= 262144u);
    std::string state_file_path;
    std::vector<uint8_t> exp_buf;
    double state_gib = 0.0;

    auto restore_state = [&](const char * stage) {
        llama_memory_clear(llama_get_memory(ctx), false);
        if (use_disk_state) {
            llama_token dummy_tok = 0;
            size_t n_tok_out = 0;
            size_t ok = llama_state_seq_load_file(ctx, state_file_path.c_str(), 0, &dummy_tok, 1, &n_tok_out);
            if (ok == 0) {
                fprintf(stderr, "llama_state_seq_load_file failed at %s\n", stage);
                unlink(state_file_path.c_str());
                std::exit(1);
            }
            int fd = open(state_file_path.c_str(), O_RDONLY);
            if (fd >= 0) {
                posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED);
                close(fd);
            }
        } else {
            size_t ok = llama_state_seq_set_data(ctx, exp_buf.data(), exp_buf.size(), 0);
            if (ok == 0) {
                fprintf(stderr, "llama_state_seq_set_data failed at %s (size=%zu)\n", stage, exp_buf.size());
                std::exit(1);
            }
        }
    };

    if (use_disk_state) {
        const char * home = std::getenv("HOME");
        std::string base_dir = (home && home[0]) ? std::string(home) + "/.cache" : std::string(".");
        std::string seed_path = base_dir + "/bench_deep_ctx_seed_" + std::to_string(getpid()) + ".bin";
        state_file_path = base_dir + "/bench_deep_ctx_state_" + std::to_string(getpid()) + ".bin";
        if (llama_state_seq_save_file(ctx, seed_path.c_str(), 0, nullptr, 0) == 0) {
            fprintf(stderr, "llama_state_seq_save_file failed\n");
            return 1;
        }
        uint8_t hdr12[12];
        FILE * fseed = std::fopen(seed_path.c_str(), "rb");
        if (!fseed || std::fread(hdr12, 1, 12, fseed) != 12) {
            fprintf(stderr, "failed reading seed file header\n");
            if (fseed) std::fclose(fseed);
            unlink(seed_path.c_str());
            return 1;
        }
        std::fclose(fseed);
        unlink(seed_path.c_str());

        FILE * fout = std::fopen(state_file_path.c_str(), "wb");
        if (!fout) {
            fprintf(stderr, "failed opening %s for write\n", state_file_path.c_str());
            return 1;
        }
        static char io_buf[4 * 1024 * 1024];
        std::setvbuf(fout, io_buf, _IOFBF, sizeof(io_buf));
        std::fwrite(hdr12, 1, 12, fout);
        Writer w;
        w.fp = fout;
        expand_kv_state_pass(seed_buf, seed_n, depth, w);
        std::fflush(fout);
        posix_fadvise(fileno(fout), 0, 0, POSIX_FADV_DONTNEED);
        std::fclose(fout);
        state_gib = w.total / (1024.0 * 1024.0 * 1024.0);
        seed_buf.clear();
        seed_buf.shrink_to_fit();
    } else {
        exp_buf = expand_kv_state(seed_buf, seed_n, depth);
        seed_buf.clear();
        seed_buf.shrink_to_fit();
        state_gib = exp_buf.size() / (1024.0 * 1024.0 * 1024.0);
    }

    // Verify restore works + warmup 1 token at depth
    restore_state("warmup");
    run_prompt(ctx, 1, 1, (int)depth);
    double t_prep = now_s() - t_seed0;

    // 3. Timed pp at depth (for reps==1 at >=512K, unlink/free state right after restore)
    const bool chain_tg = (reps == 1 && depth >= 524288u);
    double best_pp = 0.0;
    for (int r = 0; r < reps; ++r) {
        restore_state("pp");
        if (chain_tg) {
            if (use_disk_state) {
                unlink(state_file_path.c_str());
            } else {
                exp_buf.clear();
                exp_buf.shrink_to_fit();
            }
        }
        double t0 = now_s();
        run_prompt(ctx, n_pp, n_batch, (int)depth);
        double dt = now_s() - t0;
        double tps = n_pp / dt;
        if (tps > best_pp) best_pp = tps;
    }

    // 4. Timed tg at depth
    cooldown_if_configured("pre-tg");
    double best_tg = 0.0;
    for (int r = 0; r < reps; ++r) {
        int tg_pos = (int)depth;
        if (chain_tg) {
            tg_pos = (int)depth + n_pp;
        } else {
            restore_state("tg");
            if (r == reps - 1) {
                if (use_disk_state) {
                    unlink(state_file_path.c_str());
                } else {
                    exp_buf.clear();
                    exp_buf.shrink_to_fit();
                }
            }
        }
        double t0 = now_s();
        for (int i = 0; i < n_tg; ++i) {
            run_prompt(ctx, 1, 1, tg_pos + i);
        }
        llama_synchronize(ctx);
        double dt = now_s() - t0;
        double tps = n_tg / dt;
        if (tps > best_tg) best_tg = tps;
    }

    printf("RESULT kv=%-4s depth=%-6u state=%.2fGiB prep=%.1fs pp%d=%.2f tg%d=%.2f\n",
           kv_str, depth, state_gib, t_prep, n_pp, best_pp, n_tg, best_tg);
    fflush(stdout);

    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
    return 0;
}
