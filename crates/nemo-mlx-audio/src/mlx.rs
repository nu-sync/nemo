// The one-pointer handle ABI follows mlx-c 0.8.0, linked to MLX 0.32.4.
use std::{
    ffi::{CStr, CString, c_char, c_void},
    io::Write,
    path::Path,
    ptr,
    sync::Once,
};

#[repr(C)]
#[derive(Clone, Copy)]
struct Raw(*mut c_void);

impl Raw {
    const EMPTY: Self = Self(ptr::null_mut());

    fn checked(self) -> Option<Self> {
        (!self.0.is_null()).then_some(self)
    }
}

const BFLOAT16: i32 = 12;
const FLOAT32: i32 = 10;

#[link(name = "mlxc")]
unsafe extern "C" {
    fn mlx_set_error_handler(
        handler: Option<extern "C" fn(*const c_char, *mut c_void)>,
        data: *mut c_void,
        dtor: Option<extern "C" fn(*mut c_void)>,
    );
    fn mlx_version(version: *mut Raw) -> i32;
    fn mlx_string_data(version: Raw) -> *const c_char;
    fn mlx_string_free(version: Raw) -> i32;
    fn mlx_array_new_data(data: *const c_void, shape: *const i32, ndim: i32, dtype: i32) -> Raw;
    fn mlx_contiguous(out: *mut Raw, array: Raw, allow_col_major: bool, stream: Raw) -> i32;
    fn mlx_default_gpu_stream_new() -> Raw;
    fn mlx_stream_free(stream: Raw) -> i32;
    fn mlx_async_eval(outputs: Raw) -> i32;
    fn mlx_array_free(array: Raw) -> i32;
    fn mlx_array_eval(array: Raw) -> i32;
    fn mlx_array_ndim(array: Raw) -> usize;
    fn mlx_array_dim(array: Raw, dim: i32) -> i32;
    fn mlx_array_dtype(array: Raw) -> i32;
    fn mlx_array_data_bfloat16(array: Raw) -> *const u16;
    fn mlx_vector_array_new_data(data: *const Raw, size: usize) -> Raw;
    fn mlx_vector_array_free(arrays: Raw) -> i32;
    fn mlx_vector_array_get(output: *mut Raw, arrays: Raw, index: usize) -> i32;
    fn mlx_imported_function_new(path: *const c_char) -> Raw;
    fn mlx_imported_function_free(graph: Raw) -> i32;
    fn mlx_imported_function_apply(output: *mut Raw, graph: Raw, inputs: Raw) -> i32;
}

macro_rules! handle {
    ($name:ident, $free:ident) => {
        pub struct $name(Raw);

        impl Drop for $name {
            fn drop(&mut self) {
                if !self.0.0.is_null() {
                    unsafe { $free(self.0) };
                }
            }
        }
    };
}

handle!(Tensor, mlx_array_free);
handle!(Tensors, mlx_vector_array_free);
handle!(Graph, mlx_imported_function_free);
handle!(Stream, mlx_stream_free);
handle!(Version, mlx_string_free);

extern "C" fn report_error(message: *const c_char, _: *mut c_void) {
    if !message.is_null() {
        let message = unsafe { CStr::from_ptr(message) };
        let _ = writeln!(
            std::io::stderr(),
            "mlx-c audio: {}",
            message.to_string_lossy()
        );
    }
}

impl Stream {
    pub fn pinned() -> Option<Self> {
        static ERROR_HANDLER: Once = Once::new();
        // The mlx-c default exits the host process on a graph or tensor error.
        // Route its errors back to the Rust caller so the helper can fall back.
        ERROR_HANDLER.call_once(|| unsafe {
            mlx_set_error_handler(Some(report_error), ptr::null_mut(), None);
        });
        let mut version = Version(Raw::EMPTY);
        if unsafe { mlx_version(&mut version.0) } != 0 {
            return None;
        }
        let bytes = unsafe { mlx_string_data(version.0) };
        if bytes.is_null() || unsafe { CStr::from_ptr(bytes) }.to_bytes() != b"0.32.4" {
            return None;
        }
        unsafe { mlx_default_gpu_stream_new() }.checked().map(Self)
    }
}

impl Graph {
    pub fn open(path: &Path) -> Option<Self> {
        let path = CString::new(path.as_os_str().as_encoded_bytes()).ok()?;
        unsafe { mlx_imported_function_new(path.as_ptr()) }
            .checked()
            .map(Self)
    }

    pub fn apply(&self, inputs: &[&Tensor], asynchronous: bool) -> Option<Tensor> {
        // The C vector copies array handles and holds shared ownership of their data.
        let handles: Vec<_> = inputs.iter().map(|tensor| tensor.0).collect();
        let inputs = Tensors(
            unsafe { mlx_vector_array_new_data(handles.as_ptr(), handles.len()) }.checked()?,
        );
        let mut outputs = Tensors(Raw::EMPTY);
        let mut result = Tensor(Raw::EMPTY);
        unsafe {
            if mlx_imported_function_apply(&mut outputs.0, self.0, inputs.0) != 0
                || mlx_vector_array_get(&mut result.0, outputs.0, 0) != 0
                || (asynchronous && mlx_async_eval(outputs.0) != 0)
            {
                return None;
            }
        }
        Some(result)
    }
}

impl Tensor {
    pub fn waveform(audio: &[f32]) -> Option<Self> {
        let size = i32::try_from(audio.len()).ok()?;
        unsafe { mlx_array_new_data(audio.as_ptr().cast(), &size, 1, FLOAT32) }
            .checked()
            .map(Self)
    }

    pub fn contiguous(&self, stream: &Stream) -> Option<Self> {
        let mut result = Self(Raw::EMPTY);
        (unsafe { mlx_contiguous(&mut result.0, self.0, false, stream.0) } == 0).then_some(result)
    }

    pub fn copy_bf16(&self, rows: usize, width: usize, buffer: &mut Vec<u16>) -> Option<()> {
        unsafe {
            if mlx_array_ndim(self.0) != 2
                || mlx_array_dim(self.0, 0) != i32::try_from(rows).ok()?
                || mlx_array_dim(self.0, 1) != i32::try_from(width).ok()?
                || mlx_array_dtype(self.0) != BFLOAT16
                || mlx_array_eval(self.0) != 0
            {
                return None;
            }
            let data = mlx_array_data_bfloat16(self.0);
            if data.is_null() {
                return None;
            }
            buffer.clear();
            buffer.extend_from_slice(std::slice::from_raw_parts(data, rows.checked_mul(width)?));
        }
        Some(())
    }
}
