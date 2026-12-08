/* Bounded, locked anonymous/memfd-tmpfs integrity test. No asset I/O. */
#define _GNU_SOURCE
#include <errno.h>
#include <fcntl.h>
#include <inttypes.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>
#include <x86intrin.h>

static const size_t chunk = 8UL << 20;
static const char *out;

static void die(const char *s) { perror(s); exit(3); }
static double now(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec + t.tv_nsec * 1e-9;
}
static uint64_t value(size_t i, int pass) {
    uint64_t z = i + UINT64_C(0x9e3779b97f4a7c15);
    z = (z ^ (z >> 30)) * UINT64_C(0xbf58476d1ce4e5b9);
    z = (z ^ (z >> 27)) * UINT64_C(0x94d049bb133111eb);
    z ^= z >> 31;
    switch (pass) {
        case 0: return z;
        case 1: return ~z;
        case 2: return UINT64_MAX;
        case 3: return 0;
        case 4: return UINT64_C(0x0808080808080808);
        case 5: return UINT64_C(0xf7f7f7f7f7f7f7f7);
        case 6: return i & 1 ? UINT64_C(0xaaaaaaaaaaaaaaaa) : UINT64_C(0x5555555555555555);
        default: return i & 1 ? UINT64_C(0x5555555555555555) : UINT64_C(0xaaaaaaaaaaaaaaaa);
    }
}
static FILE *file(const char *name, const char *mode) {
    char path[4096];
    snprintf(path, sizeof(path), "%s/%s", out, name);
    FILE *f = fopen(path, mode);
    if (!f) die(path);
    return f;
}
static void copy_proc(const char *path, const char *name) {
    FILE *src = fopen(path, "r"), *dst = file(name, "w");
    if (!src) die(path);
    char b[8192]; size_t n;
    while ((n = fread(b, 1, sizeof(b), src)))
        if (fwrite(b, 1, n, dst) != n) die("copy proc");
    fclose(src); fclose(dst);
}
static void snapshot(const char *stage, const char *point) {
    const char *paths[] = {"meminfo", "vmstat", "diskstats", "swaps", "self/io", "self/status"};
    for (size_t i = 0; i < sizeof(paths)/sizeof(*paths); ++i) {
        char src[128], name[128];
        snprintf(src, sizeof(src), "/proc/%s", paths[i]);
        snprintf(name, sizeof(name), "%s-%s-%zu.txt", stage, point, i);
        copy_proc(src, name);
    }
}
static uint64_t pagemap(int fd, const void *p) {
    uint64_t entry;
    if (pread(fd, &entry, 8, ((uintptr_t)p / 4096) * 8) != 8) die("pagemap");
    return entry;
}
static void preserve(volatile uint64_t *p, size_t n, size_t bad, int pass,
                     int sweep, uint64_t observed, const char *stage) {
    size_t begin = (bad * 8 / chunk) * chunk, bytes = n * 8 - begin;
    if (bytes > chunk) bytes = chunk;
    uint64_t *actual = malloc(bytes), *expected = malloc(bytes);
    if (!actual || !expected) die("sample allocation");
    for (size_t i = 0; i < bytes/8; ++i) {
        actual[i] = p[begin/8+i];
        expected[i] = value(begin/8+i, pass);
    }
    FILE *f = file("first-error.observed.bin", "wb");
    fwrite(&observed, 8, 1, f); fclose(f);
    f = file("first-error.actual.bin", "wb");
    fwrite(actual, 1, bytes, f); fclose(f);
    f = file("first-error.expected.bin", "wb");
    fwrite(expected, 1, bytes, f); fclose(f);
    int pm = open("/proc/self/pagemap", O_RDONLY);
    if (pm < 0) die("pagemap open");
    f = file("first-error.pages.tsv", "w");
    for (size_t i = 0; i < bytes; i += 4096)
        fprintf(f, "%zu\t0x%016" PRIx64 "\n", begin+i, pagemap(pm, (void *)p+begin+i));
    fclose(f);
    uint64_t entry = pagemap(pm, (void *)(p+bad)); close(pm);
    uint64_t again = p[bad];
    _mm_clflush((const void *)(p+bad)); _mm_mfence();
    uint64_t uncached = p[bad];
    f = file("first-error.json", "w");
    fprintf(f, "{\"stage\":\"%s\",\"pass\":%d,\"sweep\":%d,\"offset\":%zu,"
               "\"chunk_offset\":%zu,\"bytes\":%zu,\"expected_u64\":\"%016" PRIx64 "\","
               "\"observed_u64\":\"%016" PRIx64 "\",\"reread_u64\":\"%016" PRIx64 "\","
               "\"after_clflush_u64\":\"%016" PRIx64 "\",\"pagemap\":\"%016" PRIx64 "\"}\n",
            stage,pass,sweep,bad*8,begin,bytes,value(bad,pass),observed,again,uncached,entry);
    fclose(f); free(actual); free(expected);
}
static int run(size_t bytes, const char *stage, int shmem) {
    int fd = -1;
    if (shmem) {
        fd = memfd_create("r45-tmpfs-memory", MFD_CLOEXEC);
        if (fd < 0 || ftruncate(fd, bytes)) die("memfd");
    }
    volatile uint64_t *p = mmap(NULL, bytes, PROT_READ|PROT_WRITE,
                               shmem ? MAP_SHARED : MAP_PRIVATE|MAP_ANONYMOUS, fd, 0);
    if (p == MAP_FAILED) die("mmap");
    if (madvise((void *)p, bytes, MADV_NOHUGEPAGE)) die("nohugepage");
    if (mlock((void *)p, bytes)) die("mlock");
    snapshot(stage, "locked");
    printf("{\"stage\":\"%s\",\"bytes_locked\":%zu,\"virtual_base\":\"%p\"}\n",stage,bytes,(void *)p);
    size_t n = bytes/8;
    int result = 0;
    for (int pass = 0; pass < 8 && !result; ++pass) {
        double started = now();
        for (size_t i = 0; i < n; ++i) p[i] = value(i, pass);
        _mm_mfence();
        for (int sweep = 0; sweep < 2 && !result; ++sweep) {
            for (size_t k = 0; k < n; ++k) {
                size_t i = sweep ? n-1-k : k;
                uint64_t observed = p[i];
                if (observed != value(i, pass)) {
                    preserve(p,n,i,pass,sweep,observed,stage);
                    printf("{\"stage\":\"%s\",\"pass\":%d,\"sweep\":%d,\"offset\":%zu,\"passed\":false}\n",stage,pass,sweep,i*8);
                    result = 2; break;
                }
            }
        }
        printf("{\"stage\":\"%s\",\"pass\":%d,\"passed\":%s,\"seconds\":%.3f}\n",stage,pass,result?"false":"true",now()-started);
    }
    snapshot(stage, "end");
    munlock((void *)p, bytes); munmap((void *)p, bytes);
    if (fd >= 0) close(fd);
    return result;
}
int main(int argc, char **argv) {
    if (argc != 3) { fprintf(stderr,"Usage: memory_isolation OUT BYTES\n"); return 3; }
    out = argv[1];
    size_t bytes = strtoull(argv[2], NULL, 10);
    if (bytes < chunk || bytes % chunk) return 3;
    setvbuf(stdout, NULL, _IOLBF, 0);
    if (mlockall(MCL_CURRENT)) die("mlockall");
    snapshot("all", "before");
    int result = run(bytes, "anonymous", 0);
    if (!result) result = run(bytes, "memfd-tmpfs", 1);
    snapshot("all", "after");
    printf("{\"exit_code\":%d,\"passed\":%s}\n",result,result?"false":"true");
    return result;
}
