#pragma once
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

uint64_t nm_last_error(uint8_t *buf, size_t len);
int32_t nm_device_open(uint64_t *out_dev, uint64_t *out_queue);
uint64_t nm_device_info(uint64_t dev, uint32_t what);

int32_t nm_map_file(uint64_t dev, const uint8_t *path, size_t path_len,
                    uint64_t *out_buf, uint64_t *out_file_len);
int32_t nm_buffer_new(uint64_t dev, uint64_t len, uint64_t *out_buf);
void *nm_buffer_contents(uint64_t buf);
uint64_t nm_buffer_length(uint64_t buf);

int32_t nm_library_new_source(uint64_t dev, const uint8_t *src, size_t src_len,
                              uint32_t metal4, uint64_t *out_lib);
int32_t nm_pipeline_new(uint64_t dev, uint64_t lib, const uint8_t *name, size_t name_len,
                        const uint32_t *consts, size_t n_consts, uint64_t *out_pipe);
uint64_t nm_pipeline_info(uint64_t pipe, uint32_t what);

int32_t nm_residency_new(uint64_t dev, uint64_t queue, const uint64_t *bufs, size_t n,
                         uint64_t *out_set);

int32_t nm_cb_begin(uint64_t queue, uint32_t concurrent, uint64_t *out_cb, uint64_t *out_enc);
int32_t nm_enc_pipeline(uint64_t enc, uint64_t pipe);
int32_t nm_enc_buffer(uint64_t enc, uint32_t index, uint64_t buf, uint64_t off);
int32_t nm_enc_bytes(uint64_t enc, uint32_t index, const void *src, size_t len);
int32_t nm_enc_tg_mem(uint64_t enc, uint32_t index, uint64_t bytes);
int32_t nm_enc_dispatch(uint64_t enc, uint32_t gx, uint32_t gy, uint32_t gz,
                        uint32_t tx, uint32_t ty, uint32_t tz);
int32_t nm_enc_barrier(uint64_t enc);
int32_t nm_cb_commit(uint64_t cb, uint64_t enc);
int32_t nm_cb_wait(uint64_t cb, uint64_t *gpu_start_ns, uint64_t *gpu_end_ns);
void nm_release(uint64_t handle);

#ifdef __cplusplus
}
#endif
