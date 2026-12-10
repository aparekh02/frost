// LD_PRELOAD shim: log the asahi DRM ioctls Mesa issues (VM layout, binds, compute submits).
// Build: gcc -shared -fPIC -O2 -o asahi_trace.so asahi_trace.c -ldl
#define _GNU_SOURCE
#include <dlfcn.h>
#include <stdarg.h>
#include <stdint.h>
#include <stdio.h>
#include <sys/ioctl.h>

struct vm_create { uint64_t kernel_start, kernel_end; uint32_t vm_id, pad; };
struct bind_op { uint32_t flags, handle; uint64_t offset, range, addr; };
struct vm_bind { uint32_t vm_id, num_binds, stride, pad; uint64_t userptr; };
struct submit { uint64_t syncs, cmdbuf; uint32_t flags, queue_id, in, out, cmdbuf_size, pad; };
struct cmd_header { uint16_t type, size, vdm_barrier, cdm_barrier; };
struct cmd_compute { uint32_t flags, sampler_count; uint64_t cdm_base, cdm_end, sampler_heap; };

#define NR(r) ((r) & 0xff)
#define DRM_CMD 0x40

int ioctl(int fd, unsigned long req, ...) {
    static int (*real)(int, unsigned long, ...);
    if (!real) real = dlsym(RTLD_NEXT, "ioctl");
    va_list ap; va_start(ap, req); void *arg = va_arg(ap, void *); va_end(ap);
    int ret = real(fd, req, arg);
    if (((req >> 8) & 0xff) != 'd' || NR(req) < DRM_CMD) return ret;
    switch (NR(req) - DRM_CMD) {
    case 2: { struct vm_create *v = arg;
        fprintf(stderr, "[asahi] VM_CREATE ret=%d vm=%u kernel=[%#lx, %#lx)\n", ret, v->vm_id,
                (unsigned long)v->kernel_start, (unsigned long)v->kernel_end); break; }
    case 4: { struct vm_bind *v = arg;
        for (uint32_t i = 0; i < v->num_binds; i++) {
            struct bind_op *o = (void *)(uintptr_t)(v->userptr + (uint64_t)i * v->stride);
            fprintf(stderr, "[asahi] VM_BIND ret=%d vm=%u flags=%#x handle=%u off=%#lx range=%#lx addr=[%#lx, %#lx)\n",
                    ret, v->vm_id, o->flags, o->handle, (unsigned long)o->offset, (unsigned long)o->range,
                    (unsigned long)o->addr, (unsigned long)(o->addr + o->range));
        } break; }
    case 10: { struct submit *s = arg;
        uint8_t *p = (void *)(uintptr_t)s->cmdbuf, *end = p + s->cmdbuf_size;
        fprintf(stderr, "[asahi] SUBMIT ret=%d queue=%u size=%u\n", ret, s->queue_id, s->cmdbuf_size);
        while (p + sizeof(struct cmd_header) <= end) {
            struct cmd_header *h = (void *)p;
            if (h->type == 1) { struct cmd_compute *c = (void *)(h + 1);
                fprintf(stderr, "[asahi]   COMPUTE flags=%#x samplers=%u cdm=[%#lx, %#lx) sampler_heap=%#lx\n",
                        c->flags, c->sampler_count, (unsigned long)c->cdm_base, (unsigned long)c->cdm_end,
                        (unsigned long)c->sampler_heap);
            } else fprintf(stderr, "[asahi]   cmd type=%u size=%u\n", h->type, h->size);
            if (!h->size) break;
            p += sizeof(*h) + h->size;
        } break; }
    }
    return ret;
}
