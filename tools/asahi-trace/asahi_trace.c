// LD_PRELOAD shim: log the asahi DRM ioctls Mesa issues (VM layout, binds, compute submits).
// Build: gcc -shared -fPIC -O2 -o asahi_trace.so asahi_trace.c -ldl
#define _GNU_SOURCE
#include <dlfcn.h>
#include <errno.h>
#include <stdarg.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <stdio.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <sys/types.h>

struct vm_create { uint64_t kernel_start, kernel_end; uint32_t vm_id, pad; };
struct bind_op { uint32_t flags, handle; uint64_t offset, range, addr; };
struct vm_bind { uint32_t vm_id, num_binds, stride, pad; uint64_t userptr; };
struct submit { uint64_t syncs, cmdbuf; uint32_t flags, queue_id, in, out, cmdbuf_size, pad; };
struct cmd_header { uint16_t type, size, vdm_barrier, cdm_barrier; };
struct cmd_compute { uint32_t flags, sampler_count; uint64_t cdm_base, cdm_end, sampler_heap; };

#define NR(r) ((r) & 0xff)
#define DRM_CMD 0x40

/* BO tracking so GPU VAs can be read back from the CPU (ASAHI_TRACE_CDM=1 dumps compute streams). */
struct gem_mmap_offset { uint32_t handle, flags; uint64_t offset; };
#define MAXT 8192
static struct { uint32_t handle; uint64_t off; } t_mo[MAXT]; static int n_mo;
static struct { uint64_t off; uint8_t *ptr; size_t len; } t_map[MAXT]; static int n_map;
static struct { uint32_t handle; uint64_t boff, addr, range; } t_bind[MAXT]; static int n_bind;

void *mmap(void *a, size_t len, int prot, int flags, int fd, off_t off) {
    static void *(*real)(void *, size_t, int, int, int, off_t);
    if (!real) real = dlsym(RTLD_NEXT, "mmap");
    void *r = real(a, len, prot, flags, fd, off);
    if (r != MAP_FAILED && fd >= 0 && n_map < MAXT)
        for (int i = 0; i < n_mo; i++) if (t_mo[i].off == (uint64_t)off) {
            t_map[n_map].off = off; t_map[n_map].ptr = r; t_map[n_map].len = len; n_map++; break; }
    return r;
}
void *mmap64(void *a, size_t len, int prot, int flags, int fd, off_t off) { return mmap(a, len, prot, flags, fd, off); }

static uint8_t *va_to_cpu(uint64_t va) {
    for (int i = n_bind - 1; i >= 0; i--) {
        if (va < t_bind[i].addr || va >= t_bind[i].addr + t_bind[i].range) continue;
        uint64_t boff = t_bind[i].boff + (va - t_bind[i].addr);
        for (int j = n_mo - 1; j >= 0; j--) if (t_mo[j].handle == t_bind[i].handle)
            for (int k = n_map - 1; k >= 0; k--) if (t_map[k].off == t_mo[j].off && boff < t_map[k].len)
                return t_map[k].ptr + boff;
        return NULL;
    }
    return NULL;
}

static void dump_cdm(uint64_t base, uint64_t end) {
    if (!getenv("ASAHI_TRACE_CDM")) return;
    uint32_t *w = (uint32_t *)va_to_cpu(base);
    if (!w) { fprintf(stderr, "[asahi]   cdm %#lx: not CPU-mapped\n", (unsigned long)base); return; }
    for (uint64_t i = 0; i < (end - base) / 4; i++)
        fprintf(stderr, "%s%08x%s", i % 8 ? " " : "[asahi]   cdm: ", w[i], i % 8 == 7 ? "\n" : "");
    fprintf(stderr, "\n");
}

int ioctl(int fd, unsigned long req, ...) {
    static int (*real)(int, unsigned long, ...);
    if (!real) real = dlsym(RTLD_NEXT, "ioctl");
    va_list ap; va_start(ap, req); void *arg = va_arg(ap, void *); va_end(ap);
    /* ASAHI_TRACE_BLOCK_COMPUTE=1: log compute submits but never send them to the kernel. */
    if (((req >> 8) & 0xff) == 'd' && NR(req) == DRM_CMD + 10 && getenv("ASAHI_TRACE_BLOCK_COMPUTE")) {
        struct submit *s = arg;
        uint8_t *p = (void *)(uintptr_t)s->cmdbuf, *end = p + s->cmdbuf_size;
        int compute = 0;
        while (p + sizeof(struct cmd_header) <= end) {
            struct cmd_header *h = (void *)p;
            if (h->type == 1) { struct cmd_compute *c = (void *)(h + 1);
                fprintf(stderr, "[asahi] BLOCKED SUBMIT queue=%u COMPUTE cdm=[%#lx, %#lx) samplers=%u heap=%#lx flags=%#x\n",
                        s->queue_id, (unsigned long)c->cdm_base, (unsigned long)c->cdm_end, c->sampler_count,
                        (unsigned long)c->sampler_heap, c->flags);
                dump_cdm(c->cdm_base, c->cdm_end);
                compute = 1;
            }
            if (!h->size) break;
            p += sizeof(*h) + h->size;
        }
        if (compute) { errno = EINVAL; return -1; }
    }
    int ret = real(fd, req, arg);
    int err = ret < 0 ? errno : 0;
    if (((req >> 8) & 0xff) == 'd' && getenv("ASAHI_TRACE_ALL"))
        fprintf(stderr, "[asahi] ioctl nr=%#lx size=%lu ret=%d%s%s\n", (unsigned long)NR(req),
                (unsigned long)((req >> 16) & 0x3fff), ret, err ? " " : "", err ? strerror(err) : "");
    if (((req >> 8) & 0xff) != 'd' || NR(req) < DRM_CMD) return ret;
    switch (NR(req) - DRM_CMD) {
    case 2: { struct vm_create *v = arg;
        fprintf(stderr, "[asahi] VM_CREATE ret=%d vm=%u kernel=[%#lx, %#lx)\n", ret, v->vm_id,
                (unsigned long)v->kernel_start, (unsigned long)v->kernel_end); break; }
    case 4: { struct vm_bind *v = arg;
        for (uint32_t i = 0; i < v->num_binds; i++) {
            struct bind_op *o = (void *)(uintptr_t)(v->userptr + (uint64_t)i * v->stride);
            fprintf(stderr, "[asahi] VM_BIND ret=%d%s%s vm=%u flags=%#x handle=%u off=%#lx range=%#lx addr=[%#lx, %#lx)\n",
                    ret, err ? " " : "", err ? strerror(err) : "", v->vm_id, o->flags, o->handle, (unsigned long)o->offset, (unsigned long)o->range,
                    (unsigned long)o->addr, (unsigned long)(o->addr + o->range));
            if (!ret && o->handle && n_bind < MAXT) {
                t_bind[n_bind].handle = o->handle; t_bind[n_bind].boff = o->offset;
                t_bind[n_bind].addr = o->addr; t_bind[n_bind].range = o->range; n_bind++; }
        } break; }
    case 6: { struct gem_mmap_offset *m = arg;
        if (!ret && n_mo < MAXT) { t_mo[n_mo].handle = m->handle; t_mo[n_mo].off = m->offset; n_mo++; }
        break; }
    case 10: { struct submit *s = arg;
        uint8_t *p = (void *)(uintptr_t)s->cmdbuf, *end = p + s->cmdbuf_size;
        fprintf(stderr, "[asahi] SUBMIT ret=%d queue=%u size=%u\n", ret, s->queue_id, s->cmdbuf_size);
        while (p + sizeof(struct cmd_header) <= end) {
            struct cmd_header *h = (void *)p;
            if (h->type == 1) { struct cmd_compute *c = (void *)(h + 1);
                fprintf(stderr, "[asahi]   COMPUTE flags=%#x samplers=%u cdm=[%#lx, %#lx) sampler_heap=%#lx\n",
                        c->flags, c->sampler_count, (unsigned long)c->cdm_base, (unsigned long)c->cdm_end,
                        (unsigned long)c->sampler_heap);
                dump_cdm(c->cdm_base, c->cdm_end);
            } else {
                fprintf(stderr, "[asahi]   cmd type=%u size=%u\n", h->type, h->size);
                if (getenv("ASAHI_TRACE_DUMP")) {   /* raw payload, 16 bytes per line */
                    uint8_t *q = (uint8_t *)(h + 1);
                    for (unsigned i = 0; i < h->size; i += 16) {
                        fprintf(stderr, "[asahi]     %03x:", i);
                        for (unsigned j = i; j < i + 16 && j < h->size; j++) fprintf(stderr, " %02x", q[j]);
                        fprintf(stderr, "\n");
                    }
                }
            }
            if (!h->size) break;
            p += sizeof(*h) + h->size;
        } break; }
    }
    errno = err ? err : errno;
    return ret;
}
