//! Safe Rust wrapper over the Objective-C Metal 4 bridge (`metal_bridge.m`).

use anyhow::{Result, bail};
use std::ffi::c_void;
use std::path::Path;

unsafe extern "C" {
    fn nm_last_error(buf: *mut u8, len: usize) -> u64;
    fn nm_device_open(out_dev: *mut u64, out_queue: *mut u64) -> i32;
    fn nm_device_info(dev: u64, what: u32) -> u64;

    fn nm_map_file(
        dev: u64,
        path: *const u8,
        path_len: usize,
        out_buf: *mut u64,
        out_file_len: *mut u64,
    ) -> i32;
    fn nm_buffer_new(dev: u64, len: u64, out_buf: *mut u64) -> i32;
    fn nm_buffer_contents(buf: u64) -> *mut c_void;
    fn nm_buffer_length(buf: u64) -> u64;

    fn nm_library_new_source(
        dev: u64,
        src: *const u8,
        src_len: usize,
        metal4: u32,
        out_lib: *mut u64,
    ) -> i32;
    fn nm_pipeline_new(
        dev: u64,
        lib: u64,
        name: *const u8,
        name_len: usize,
        consts: *const u32,
        n_consts: usize,
        out_pipe: *mut u64,
    ) -> i32;
    fn nm_pipeline_info(pipe: u64, what: u32) -> u64;

    fn nm_residency_new(dev: u64, queue: u64, bufs: *const u64, n: usize, out_set: *mut u64)
    -> i32;

    fn nm_cb_begin(queue: u64, concurrent: u32, out_cb: *mut u64, out_enc: *mut u64) -> i32;
    fn nm_enc_pipeline(enc: u64, pipe: u64) -> i32;
    fn nm_enc_buffer(enc: u64, index: u32, buf: u64, off: u64) -> i32;
    fn nm_enc_bytes(enc: u64, index: u32, src: *const c_void, len: usize) -> i32;
    fn nm_enc_tg_mem(enc: u64, index: u32, bytes: u64) -> i32;
    fn nm_enc_dispatch(enc: u64, gx: u32, gy: u32, gz: u32, tx: u32, ty: u32, tz: u32) -> i32;
    fn nm_enc_barrier(enc: u64) -> i32;
    fn nm_cb_commit(cb: u64, enc: u64) -> i32;
    fn nm_cb_wait(cb: u64, gpu_start_ns: *mut u64, gpu_end_ns: *mut u64) -> i32;
    fn nm_release(handle: u64);
}

fn last_err() -> String {
    let mut buf = [0u8; 4096];
    let n = unsafe { nm_last_error(buf.as_mut_ptr(), buf.len()) } as usize;
    String::from_utf8_lossy(&buf[..n]).into_owned()
}

fn check(rc: i32, ctx: &str) -> Result<()> {
    if rc == 0 {
        Ok(())
    } else {
        bail!("{ctx}: {}", last_err())
    }
}

pub struct Gpu {
    dev: u64,
    queue: u64,
}

unsafe impl Send for Gpu {}
unsafe impl Sync for Gpu {}

impl Gpu {
    pub fn open() -> Result<Self> {
        let (mut dev, mut queue) = (0u64, 0u64);
        check(
            unsafe { nm_device_open(&mut dev, &mut queue) },
            "nm_device_open",
        )?;
        Ok(Self { dev, queue })
    }

    pub fn max_buffer_length(&self) -> u64 {
        unsafe { nm_device_info(self.dev, 0) }
    }

    pub fn recommended_working_set(&self) -> u64 {
        unsafe { nm_device_info(self.dev, 1) }
    }

    pub fn buffer(&self, len: u64) -> Result<Buf> {
        let mut h = 0u64;
        check(
            unsafe { nm_buffer_new(self.dev, len, &mut h) },
            "nm_buffer_new",
        )?;
        Ok(Buf {
            handle: h,
            file_len: len,
        })
    }

    pub fn map_file(&self, path: &Path) -> Result<Buf> {
        let s = path.as_os_str().as_encoded_bytes();
        let (mut h, mut flen) = (0u64, 0u64);
        check(
            unsafe { nm_map_file(self.dev, s.as_ptr(), s.len(), &mut h, &mut flen) },
            "nm_map_file",
        )?;
        Ok(Buf {
            handle: h,
            file_len: flen,
        })
    }

    pub fn compile_library(&self, source: &str, metal4: bool) -> Result<Library> {
        let mut h = 0u64;
        check(
            unsafe {
                nm_library_new_source(
                    self.dev,
                    source.as_ptr(),
                    source.len(),
                    if metal4 { 1 } else { 0 },
                    &mut h,
                )
            },
            "nm_library_new_source",
        )?;
        Ok(Library {
            dev: self.dev,
            handle: h,
        })
    }

    pub fn residency_set(&self, bufs: &[&Buf]) -> Result<ResidencySet> {
        let handles: Vec<u64> = bufs.iter().map(|b| b.handle).collect();
        let mut h = 0u64;
        check(
            unsafe {
                nm_residency_new(
                    self.dev,
                    self.queue,
                    handles.as_ptr(),
                    handles.len(),
                    &mut h,
                )
            },
            "nm_residency_new",
        )?;
        Ok(ResidencySet { handle: h })
    }

    pub fn begin_cb(&self, concurrent: bool) -> Result<CmdEncoder> {
        let (mut cb, mut enc) = (0u64, 0u64);
        check(
            unsafe {
                nm_cb_begin(
                    self.queue,
                    if concurrent { 1 } else { 0 },
                    &mut cb,
                    &mut enc,
                )
            },
            "nm_cb_begin",
        )?;
        Ok(CmdEncoder {
            cb,
            enc,
            committed: false,
        })
    }
}

impl Drop for Gpu {
    fn drop(&mut self) {
        unsafe {
            nm_release(self.queue);
            nm_release(self.dev);
        }
    }
}

pub struct Buf {
    handle: u64,
    file_len: u64,
}

unsafe impl Send for Buf {}
unsafe impl Sync for Buf {}

impl Buf {
    pub fn len(&self) -> u64 {
        self.file_len
    }

    pub fn is_empty(&self) -> bool {
        self.file_len == 0
    }

    pub fn metal_len(&self) -> u64 {
        unsafe { nm_buffer_length(self.handle) }
    }

    pub fn as_ptr(&self) -> *const u8 {
        unsafe { nm_buffer_contents(self.handle) as *const u8 }
    }

    pub fn as_mut_ptr(&self) -> *mut u8 {
        unsafe { nm_buffer_contents(self.handle) as *mut u8 }
    }

    pub fn as_slice<T: Copy>(&self, count: usize) -> &[T] {
        unsafe { std::slice::from_raw_parts(self.as_ptr() as *const T, count) }
    }

    pub fn as_mut_slice<T: Copy>(&mut self, count: usize) -> &mut [T] {
        unsafe { std::slice::from_raw_parts_mut(self.as_mut_ptr() as *mut T, count) }
    }

    pub fn slice_at(&self, offset: u64) -> BufSlice<'_> {
        BufSlice { buf: self, offset }
    }
}

impl Drop for Buf {
    fn drop(&mut self) {
        unsafe { nm_release(self.handle) };
    }
}

#[derive(Clone, Copy)]
pub struct BufSlice<'a> {
    pub buf: &'a Buf,
    pub offset: u64,
}

pub struct Library {
    dev: u64,
    handle: u64,
}

unsafe impl Send for Library {}
unsafe impl Sync for Library {}

impl Library {
    pub fn pipeline(&self, name: &str, consts: &[u32]) -> Result<Pipe> {
        let mut h = 0u64;
        check(
            unsafe {
                nm_pipeline_new(
                    self.dev,
                    self.handle,
                    name.as_ptr(),
                    name.len(),
                    if consts.is_empty() {
                        std::ptr::null()
                    } else {
                        consts.as_ptr()
                    },
                    consts.len(),
                    &mut h,
                )
            },
            name,
        )?;
        Ok(Pipe { handle: h })
    }
}

impl Drop for Library {
    fn drop(&mut self) {
        unsafe { nm_release(self.handle) };
    }
}

pub struct Pipe {
    handle: u64,
}

unsafe impl Send for Pipe {}
unsafe impl Sync for Pipe {}

impl Pipe {
    pub fn max_threads_per_tg(&self) -> u64 {
        unsafe { nm_pipeline_info(self.handle, 0) }
    }

    pub fn static_tg_mem(&self) -> u64 {
        unsafe { nm_pipeline_info(self.handle, 2) }
    }
}

impl Drop for Pipe {
    fn drop(&mut self) {
        unsafe { nm_release(self.handle) };
    }
}

pub struct ResidencySet {
    handle: u64,
}

unsafe impl Send for ResidencySet {}
unsafe impl Sync for ResidencySet {}

impl Drop for ResidencySet {
    fn drop(&mut self) {
        unsafe { nm_release(self.handle) };
    }
}

pub struct CmdEncoder {
    cb: u64,
    enc: u64,
    committed: bool,
}

impl CmdEncoder {
    #[inline]
    pub fn set_pipeline(&mut self, pipe: &Pipe) {
        unsafe { nm_enc_pipeline(self.enc, pipe.handle) };
    }

    #[inline]
    pub fn set_buf(&mut self, index: u32, buf: &Buf, offset: u64) -> Result<()> {
        check(
            unsafe { nm_enc_buffer(self.enc, index, buf.handle, offset) },
            "nm_enc_buffer",
        )
    }

    #[inline]
    pub fn set_slice(&mut self, index: u32, s: BufSlice<'_>) -> Result<()> {
        self.set_buf(index, s.buf, s.offset)
    }

    #[inline]
    pub fn set_bytes<T: Copy>(&mut self, index: u32, val: &T) -> Result<()> {
        check(
            unsafe {
                nm_enc_bytes(
                    self.enc,
                    index,
                    (val as *const T) as *const c_void,
                    std::mem::size_of::<T>(),
                )
            },
            "nm_enc_bytes",
        )
    }

    #[inline]
    pub fn set_tg_mem(&mut self, index: u32, bytes: u64) {
        unsafe { nm_enc_tg_mem(self.enc, index, bytes) };
    }

    #[inline]
    pub fn dispatch(&mut self, grid: (u32, u32, u32), tg: (u32, u32, u32)) {
        unsafe { nm_enc_dispatch(self.enc, grid.0, grid.1, grid.2, tg.0, tg.1, tg.2) };
    }

    #[inline]
    pub fn barrier(&mut self) {
        unsafe { nm_enc_barrier(self.enc) };
    }

    pub fn commit(mut self) -> Result<CommittedCb> {
        check(unsafe { nm_cb_commit(self.cb, self.enc) }, "nm_cb_commit")?;
        self.committed = true;
        Ok(CommittedCb {
            cb: self.cb,
            waited: false,
        })
    }
}

impl Drop for CmdEncoder {
    fn drop(&mut self) {
        if !self.committed {
            unsafe {
                nm_release(self.enc);
                nm_release(self.cb);
            }
        }
    }
}

pub struct CommittedCb {
    cb: u64,
    waited: bool,
}

impl CommittedCb {
    /// Wait for GPU completion and return `(gpu_duration_ms)`.
    pub fn wait(mut self) -> Result<f64> {
        let (mut t0, mut t1) = (0u64, 0u64);
        check(
            unsafe { nm_cb_wait(self.cb, &mut t0, &mut t1) },
            "nm_cb_wait",
        )?;
        self.waited = true;
        Ok(if t1 > t0 { (t1 - t0) as f64 / 1e6 } else { 0.0 })
    }
}

impl Drop for CommittedCb {
    fn drop(&mut self) {
        if !self.waited {
            unsafe { nm_release(self.cb) };
        }
    }
}
