// Direct Apple Metal 4 bridge for Nemo's Cohere Transcribe 2 inference engine.
// Zero C++, zero build-time MetalToolchain requirement (runtime MSL compilation).
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <errno.h>
#include <fcntl.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include "metal_bridge.h"

static _Thread_local char nm_err[4096];

static int32_t nm_fail(const char *msg) {
    strlcpy(nm_err, msg ? msg : "unknown error", sizeof(nm_err));
    return -1;
}

static int32_t nm_fail_ns(NSError *e, const char *fb) {
    return nm_fail(e ? e.localizedDescription.UTF8String : fb);
}

static uint64_t nm_keep(id o) {
    return (uint64_t)(uintptr_t)(__bridge_retained void *)o;
}

#define NM_OBJ(T, h) ((__bridge T)(void *)(uintptr_t)(h))

uint64_t nm_last_error(uint8_t *buf, size_t len) {
    size_t n = strlen(nm_err);
    size_t copy = n < len ? n : len;
    if (copy > 0) memcpy(buf, nm_err, copy);
    return copy;
}

int32_t nm_device_open(uint64_t *out_dev, uint64_t *out_queue) {
    @autoreleasepool {
        id<MTLDevice> d = MTLCreateSystemDefaultDevice();
        if (!d) return nm_fail("no Metal device");
        id<MTLCommandQueue> q = [d newCommandQueue];
        if (!q) return nm_fail("no Metal command queue");
        *out_dev = nm_keep(d);
        *out_queue = nm_keep(q);
        return 0;
    }
}

uint64_t nm_device_info(uint64_t dev, uint32_t what) {
    id<MTLDevice> d = NM_OBJ(id<MTLDevice>, dev);
    switch (what) {
        case 0: return d.maxBufferLength;
        case 1: return d.recommendedMaxWorkingSetSize;
        case 2: return d.currentAllocatedSize;
        case 3: return [d supportsFamily:MTLGPUFamilyApple9] ? 1 : 0;
        case 4: return (uint64_t)getpagesize();
        default: return 0;
    }
}

int32_t nm_map_file(uint64_t dev, const uint8_t *path, size_t path_len,
                    uint64_t *out_buf, uint64_t *out_file_len) {
    @autoreleasepool {
        char p[4096];
        if (path_len >= sizeof(p)) return nm_fail("path too long");
        memcpy(p, path, path_len);
        p[path_len] = 0;
        int fd = open(p, O_RDONLY | O_CLOEXEC);
        if (fd < 0) return nm_fail(strerror(errno));
        struct stat st;
        if (fstat(fd, &st) != 0 || st.st_size <= 0) {
            close(fd);
            return nm_fail("cannot stat weight file");
        }
        size_t page = (size_t)getpagesize();
        size_t map_len = ((size_t)st.st_size + page - 1) & ~(page - 1);
        void *m = mmap(NULL, map_len, PROT_READ, MAP_SHARED, fd, 0);
        close(fd);
        if (m == MAP_FAILED) return nm_fail(strerror(errno));
        id<MTLBuffer> b = [NM_OBJ(id<MTLDevice>, dev)
            newBufferWithBytesNoCopy:m
                              length:map_len
                             options:MTLResourceStorageModeShared
                         deallocator:^(void *ptr, NSUInteger len) {
                             munmap(ptr, len);
                         }];
        if (!b) {
            munmap(m, map_len);
            return nm_fail("newBufferWithBytesNoCopy failed");
        }
        *out_buf = nm_keep(b);
        *out_file_len = (uint64_t)st.st_size;
        return 0;
    }
}

int32_t nm_buffer_new(uint64_t dev, uint64_t len, uint64_t *out_buf) {
    @autoreleasepool {
        uint64_t alloc_len = len > 0 ? len : 16;
        id<MTLBuffer> b = [NM_OBJ(id<MTLDevice>, dev)
            newBufferWithLength:alloc_len
                        options:MTLResourceStorageModeShared];
        if (!b) return nm_fail("newBufferWithLength failed");
        *out_buf = nm_keep(b);
        return 0;
    }
}

void *nm_buffer_contents(uint64_t buf) {
    return NM_OBJ(id<MTLBuffer>, buf).contents;
}

uint64_t nm_buffer_length(uint64_t buf) {
    return NM_OBJ(id<MTLBuffer>, buf).length;
}

int32_t nm_library_new_source(uint64_t dev, const uint8_t *src, size_t src_len,
                              uint32_t metal4, uint64_t *out_lib) {
    @autoreleasepool {
        NSError *e = nil;
        NSString *s = [[NSString alloc] initWithBytes:src
                                               length:src_len
                                             encoding:NSUTF8StringEncoding];
        if (!s) return nm_fail("invalid UTF-8 shader source");
        MTLCompileOptions *o = [MTLCompileOptions new];
#if defined(MTLLanguageVersion4_0) || __MAC_OS_X_VERSION_MAX_ALLOWED >= 260000
        if (metal4) {
            o.languageVersion = (MTLLanguageVersion)((4 << 16) | 0);
        } else {
            o.languageVersion = MTLLanguageVersion3_2;
        }
#else
        (void)metal4;
        o.languageVersion = MTLLanguageVersion3_2;
#endif
        id<MTLLibrary> l = [NM_OBJ(id<MTLDevice>, dev) newLibraryWithSource:s
                                                                    options:o
                                                                      error:&e];
        if (!l) return nm_fail_ns(e, "Metal shader compilation failed");
        *out_lib = nm_keep(l);
        return 0;
    }
}

int32_t nm_pipeline_new(uint64_t dev, uint64_t lib, const uint8_t *name, size_t name_len,
                        const uint32_t *consts, size_t n_consts, uint64_t *out_pipe) {
    @autoreleasepool {
        NSError *e = nil;
        NSString *s = [[NSString alloc] initWithBytes:name
                                               length:name_len
                                             encoding:NSUTF8StringEncoding];
        id<MTLFunction> f = nil;
        if (n_consts > 0) {
            MTLFunctionConstantValues *v = [MTLFunctionConstantValues new];
            for (size_t i = 0; i < n_consts; i++) {
                [v setConstantValue:&consts[i] type:MTLDataTypeUInt atIndex:i];
            }
            f = [NM_OBJ(id<MTLLibrary>, lib) newFunctionWithName:s
                                                  constantValues:v
                                                           error:&e];
        } else {
            f = [NM_OBJ(id<MTLLibrary>, lib) newFunctionWithName:s];
        }
        if (!f) return nm_fail_ns(e, "Metal kernel function not found");
        id<MTLComputePipelineState> p = [NM_OBJ(id<MTLDevice>, dev)
            newComputePipelineStateWithFunction:f
                                          error:&e];
        if (!p) return nm_fail_ns(e, "Metal pipeline creation failed");
        *out_pipe = nm_keep(p);
        return 0;
    }
}

uint64_t nm_pipeline_info(uint64_t pipe, uint32_t what) {
    id<MTLComputePipelineState> p = NM_OBJ(id<MTLComputePipelineState>, pipe);
    switch (what) {
        case 0: return p.maxTotalThreadsPerThreadgroup;
        case 1: return p.threadExecutionWidth;
        case 2: return p.staticThreadgroupMemoryLength;
        default: return 0;
    }
}

int32_t nm_residency_new(uint64_t dev, uint64_t queue, const uint64_t *bufs, size_t n,
                         uint64_t *out_set) {
    @autoreleasepool {
        NSError *e = nil;
        MTLResidencySetDescriptor *d = [MTLResidencySetDescriptor new];
        d.initialCapacity = n;
        id<MTLResidencySet> s = [NM_OBJ(id<MTLDevice>, dev)
            newResidencySetWithDescriptor:d
                                    error:&e];
        if (!s) return nm_fail_ns(e, "MTLResidencySet creation failed");
        for (size_t i = 0; i < n; i++) {
            [s addAllocation:NM_OBJ(id<MTLBuffer>, bufs[i])];
        }
        [s commit];
        [s requestResidency];
        [NM_OBJ(id<MTLCommandQueue>, queue) addResidencySet:s];
        *out_set = nm_keep(s);
        return 0;
    }
}

int32_t nm_cb_begin(uint64_t queue, uint32_t concurrent, uint64_t *out_cb, uint64_t *out_enc) {
    @autoreleasepool {
        id<MTLCommandBuffer> cb = [NM_OBJ(id<MTLCommandQueue>, queue)
            commandBufferWithUnretainedReferences];
        if (!cb) return nm_fail("no command buffer");
        MTLDispatchType dtype = concurrent ? MTLDispatchTypeConcurrent : MTLDispatchTypeSerial;
        id<MTLComputeCommandEncoder> e = [cb computeCommandEncoderWithDispatchType:dtype];
        if (!e) return nm_fail("no compute command encoder");
        *out_cb = nm_keep(cb);
        *out_enc = nm_keep(e);
        return 0;
    }
}

int32_t nm_enc_pipeline(uint64_t enc, uint64_t pipe) {
    [NM_OBJ(id<MTLComputeCommandEncoder>, enc)
        setComputePipelineState:NM_OBJ(id<MTLComputePipelineState>, pipe)];
    return 0;
}

int32_t nm_enc_buffer(uint64_t enc, uint32_t index, uint64_t buf, uint64_t off) {
    id<MTLBuffer> b = NM_OBJ(id<MTLBuffer>, buf);
    if (!b || off >= b.length || index > 30) return nm_fail("invalid buffer binding");
    [NM_OBJ(id<MTLComputeCommandEncoder>, enc) setBuffer:b offset:off atIndex:index];
    return 0;
}

int32_t nm_enc_bytes(uint64_t enc, uint32_t index, const void *src, size_t len) {
    if (len == 0 || len > 4096 || index > 30) return nm_fail("invalid bytes binding");
    [NM_OBJ(id<MTLComputeCommandEncoder>, enc) setBytes:src length:len atIndex:index];
    return 0;
}

int32_t nm_enc_tg_mem(uint64_t enc, uint32_t index, uint64_t bytes) {
    [NM_OBJ(id<MTLComputeCommandEncoder>, enc) setThreadgroupMemoryLength:bytes atIndex:index];
    return 0;
}

int32_t nm_enc_dispatch(uint64_t enc, uint32_t gx, uint32_t gy, uint32_t gz,
                        uint32_t tx, uint32_t ty, uint32_t tz) {
    [NM_OBJ(id<MTLComputeCommandEncoder>, enc)
         dispatchThreadgroups:MTLSizeMake(gx, gy, gz)
        threadsPerThreadgroup:MTLSizeMake(tx, ty, tz)];
    return 0;
}

int32_t nm_enc_barrier(uint64_t enc) {
    [NM_OBJ(id<MTLComputeCommandEncoder>, enc)
        memoryBarrierWithScope:MTLBarrierScopeBuffers];
    return 0;
}

int32_t nm_cb_commit(uint64_t cb, uint64_t enc) {
    @autoreleasepool {
        id<MTLComputeCommandEncoder> e =
            (__bridge_transfer id<MTLComputeCommandEncoder>)(void *)(uintptr_t)enc;
        [e endEncoding];
        [NM_OBJ(id<MTLCommandBuffer>, cb) commit];
        return 0;
    }
}

int32_t nm_cb_wait(uint64_t cb, uint64_t *gpu_start_ns, uint64_t *gpu_end_ns) {
    @autoreleasepool {
        id<MTLCommandBuffer> c =
            (__bridge_transfer id<MTLCommandBuffer>)(void *)(uintptr_t)cb;
        [c waitUntilCompleted];
        if (gpu_start_ns) *gpu_start_ns = (uint64_t)(c.GPUStartTime * 1e9);
        if (gpu_end_ns) *gpu_end_ns = (uint64_t)(c.GPUEndTime * 1e9);
        if (c.status != MTLCommandBufferStatusCompleted) {
            return nm_fail_ns(c.error, "Metal command buffer failed");
        }
        return 0;
    }
}

void nm_release(uint64_t handle) {
    if (handle) {
        id o = (__bridge_transfer id)(void *)(uintptr_t)handle;
        (void)o;
    }
}
