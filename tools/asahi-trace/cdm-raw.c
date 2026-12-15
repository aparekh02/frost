// Minimal raw asahi compute submit: a hand-built CDM stream with no launch.
//
//   cdm-raw [--no-submit] [--words HEX,HEX,...]
//
// Default stream: Barrier (0x600fffff) + Stream Terminate (0x40000000), at
// 0x2ffff60400 inside a 32 KiB zeroed buffer bound at 0x2ffff60000; nothing is bound
// from 0x2ffff68000. If the CDM honours Stream Terminate the job completes; if it
// keeps parsing it faults at 0x2ffff68000 (the kernel log names the address).
//
// --no-submit does everything (VM, GEM, bind, queue, syncobj, stream, validation-
// relevant layout) except the SUBMIT ioctl, so it is safe to run any time.
//
// Build: gcc -O2 -Wall -o cdm-raw cdm-raw.c
#include <errno.h>
#include <fcntl.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <time.h>
#include <unistd.h>

#define DRM_IOCTL_BASE 'd'
#define DRM_COMMAND_BASE 0x40
#define ASAHI_IOWR(nr, T) _IOWR(DRM_IOCTL_BASE, DRM_COMMAND_BASE + (nr), T)
#define ASAHI_IOW(nr, T) _IOW(DRM_IOCTL_BASE, DRM_COMMAND_BASE + (nr), T)

struct vm_create { uint64_t kernel_start, kernel_end; uint32_t vm_id, pad; };
struct gem_create { uint64_t size; uint32_t flags, vm_id, handle, pad; };
struct gem_mmap_offset { uint32_t handle, flags; uint64_t offset; };
struct bind_op { uint32_t flags, handle; uint64_t offset, range, addr; };
struct vm_bind { uint32_t vm_id, num_binds, stride, pad; uint64_t userptr; };
struct queue_create { uint32_t flags, vm_id, priority, queue_id; uint64_t usc_exec_base; };
struct asahi_sync { uint32_t sync_type, handle; uint64_t timeline_value; };
struct submit { uint64_t syncs, cmdbuf; uint32_t flags, queue_id, in_sync_count, out_sync_count, cmdbuf_size, pad; };
struct cmd_header { uint16_t type, size, vdm_barrier, cdm_barrier; };
struct cmd_compute {
    uint32_t flags, sampler_count;
    uint64_t cdm_base, cdm_end, sampler_heap;
    uint32_t helper_binary, helper_cfg; uint64_t helper_data;
    uint32_t ts[4];
};
struct syncobj_create { uint32_t handle, flags; };
struct syncobj_wait { uint64_t handles; int64_t timeout_nsec; uint32_t count_handles, flags, first_signaled, pad; uint64_t deadline_nsec; };

#define IOCTL_VM_CREATE   ASAHI_IOWR(2, struct vm_create)
#define IOCTL_VM_BIND     ASAHI_IOW(4, struct vm_bind)
#define IOCTL_GEM_CREATE  ASAHI_IOWR(5, struct gem_create)
#define IOCTL_GEM_MMAP    ASAHI_IOWR(6, struct gem_mmap_offset)
#define IOCTL_QUEUE_CREATE ASAHI_IOWR(8, struct queue_create)
#define IOCTL_SUBMIT      ASAHI_IOW(10, struct submit)
#define IOCTL_SYNCOBJ_CREATE _IOWR(DRM_IOCTL_BASE, 0xBF, struct syncobj_create)
#define IOCTL_SYNCOBJ_WAIT   _IOWR(DRM_IOCTL_BASE, 0xC3, struct syncobj_wait)

#define BO_VA     0x2ffff60000ull
#define BO_SIZE   0x8000ull
#define STREAM_OFF 0x400ull

static int fd;
static void xioctl(unsigned long req, void *arg, const char *what) {
    if (ioctl(fd, req, arg) < 0) { fprintf(stderr, "cdm-raw: %s failed: %s\n", what, strerror(errno)); exit(1); }
}

int main(int argc, char **argv) {
    int submit_it = 1;
    uint32_t words[64] = {0x600fffff, 0x40000000};
    unsigned nwords = 2;
    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--no-submit")) submit_it = 0;
        else if (!strcmp(argv[i], "--words") && i + 1 < argc) {
            nwords = 0;
            for (char *t = strtok(argv[++i], ","); t && nwords < 64; t = strtok(NULL, ","))
                words[nwords++] = (uint32_t)strtoul(t, NULL, 16);
        } else { fprintf(stderr, "usage: cdm-raw [--no-submit] [--words HEX,...]\n"); return 64; }
    }

    fd = open("/dev/dri/renderD128", O_RDWR | O_CLOEXEC);
    if (fd < 0) { perror("open renderD128"); return 1; }

    struct vm_create vc = {.kernel_start = 0x10e0000000ull, .kernel_end = 0x1100000000ull};
    xioctl(IOCTL_VM_CREATE, &vc, "VM_CREATE");
    struct gem_create gc = {.size = BO_SIZE, .flags = 1 /* WRITEBACK */};
    xioctl(IOCTL_GEM_CREATE, &gc, "GEM_CREATE");
    struct gem_mmap_offset mo = {.handle = gc.handle};
    xioctl(IOCTL_GEM_MMAP, &mo, "GEM_MMAP_OFFSET");
    uint8_t *map = mmap(NULL, BO_SIZE, PROT_READ | PROT_WRITE, MAP_SHARED, fd, mo.offset);
    if (map == MAP_FAILED) { perror("mmap"); return 1; }
    memset(map, 0, BO_SIZE);
    memcpy(map + STREAM_OFF, words, nwords * 4);
    __sync_synchronize();

    struct bind_op op = {.flags = 2 | 4, .handle = gc.handle, .range = BO_SIZE, .addr = BO_VA};
    struct vm_bind vb = {.vm_id = vc.vm_id, .num_binds = 1, .stride = sizeof op, .userptr = (uintptr_t)&op};
    xioctl(IOCTL_VM_BIND, &vb, "VM_BIND");
    struct queue_create qc = {.vm_id = vc.vm_id, .priority = 1, .usc_exec_base = 1ull << 40};
    xioctl(IOCTL_QUEUE_CREATE, &qc, "QUEUE_CREATE");
    struct syncobj_create sc = {0};
    xioctl(IOCTL_SYNCOBJ_CREATE, &sc, "SYNCOBJ_CREATE");

    struct { struct cmd_header h; struct cmd_compute c; } cmd = {
        .h = {.type = 1, .size = sizeof(struct cmd_compute), .vdm_barrier = 0xffff, .cdm_barrier = 0xffff},
        .c = {.cdm_base = BO_VA + STREAM_OFF, .cdm_end = BO_VA + STREAM_OFF + nwords * 4},
    };
    struct asahi_sync out = {.sync_type = 0, .handle = sc.handle};
    struct submit s = {.syncs = (uintptr_t)&out, .cmdbuf = (uintptr_t)&cmd, .queue_id = qc.queue_id,
                       .out_sync_count = 1, .cmdbuf_size = sizeof cmd};
    printf("vm=%u bo=%u queue=%u stream=[%#llx, %#llx) words:", vc.vm_id, gc.handle, qc.queue_id,
           (unsigned long long)cmd.c.cdm_base, (unsigned long long)cmd.c.cdm_end);
    for (unsigned i = 0; i < nwords; i++) printf(" %08x", words[i]);
    printf("\nguard (first unbound VA after the stream buffer): %#llx\n", BO_VA + BO_SIZE);
    if (!submit_it) { printf("NO-SUBMIT: setup ok, not submitting\n"); return 0; }

    struct timespec t0; clock_gettime(CLOCK_MONOTONIC, &t0);
    xioctl(IOCTL_SUBMIT, &s, "SUBMIT");
    uint32_t h = sc.handle;
    struct syncobj_wait w = {.handles = (uintptr_t)&h, .count_handles = 1,
                             .timeout_nsec = (int64_t)t0.tv_sec * 1000000000 + t0.tv_nsec + 3000000000ll};
    int r = ioctl(fd, IOCTL_SYNCOBJ_WAIT, &w);
    struct timespec t1; clock_gettime(CLOCK_MONOTONIC, &t1);
    double ms = (t1.tv_sec - t0.tv_sec) * 1e3 + (t1.tv_nsec - t0.tv_nsec) / 1e6;
    if (r == 0) printf("SIGNALED after %.3f ms (check the kernel log for an error on the fence)\n", ms);
    else printf("WAIT FAILED: %s after %.3f ms\n", strerror(errno), ms);
    return r == 0 ? 0 : 2;
}
