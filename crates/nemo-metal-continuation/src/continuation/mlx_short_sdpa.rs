// mlx-c 0.8.0 function signatures. The dynamic library is optional unless the
// model requests the 3–8 row fallback that cannot use MLX's fused GQA kernels.
use std::{
    ffi::{CStr, CString, c_char, c_void},
    path::Path,
    ptr::{self, NonNull},
};

use anyhow::{Context, Result, ensure};
use objc2_metal::MTLBuffer;

use crate::continuation::{Buffer, mlx_sdpa::SCALE};

#[repr(C)]
#[derive(Clone, Copy)]
struct Handle(*mut c_void);

impl Handle {
    const EMPTY: Self = Self(ptr::null_mut());
}

macro_rules! mlx_api {
    ($($symbol:ident $args:tt -> $return:ty),+ $(,)?) => {
        struct Api {
            $($symbol: unsafe extern "C" fn $args -> $return,)+
        }
        impl Api {
            fn load(library: &Library) -> Result<Self> {
                Ok(Self {
                    $($symbol: {
                        let name = c_name(concat!(stringify!($symbol), "\0"));
                        let raw = library.symbol(name)?;
                        // mlx-c functions have the published handle and argument ABI.
                        unsafe { std::mem::transmute::<*mut c_void, unsafe extern "C" fn $args -> $return>(raw.as_ptr()) }
                    },)+
                })
            }
        }
    };
}

const fn c_name(value: &'static str) -> &'static CStr {
    match CStr::from_bytes_with_nul(value.as_bytes()) {
        Ok(c) => c,
        Err(_) => panic!("invalid symbol"),
    }
}

mlx_api! {
    mlx_version(*mut Handle) -> i32,
    mlx_string_data(Handle) -> *const c_char,
    mlx_string_free(Handle) -> i32,
    mlx_default_gpu_stream_new() -> Handle,
    mlx_stream_free(Handle) -> i32,
    mlx_array_new_data(*const c_void, *const i32, i32, i32) -> Handle,
    mlx_array_free(Handle) -> i32,
    mlx_array_eval(Handle) -> i32,
    mlx_array_data_bfloat16(Handle) -> *const u16,
    mlx_transpose_axes(*mut Handle, Handle, *const i32, usize, Handle) -> i32,
    mlx_contiguous(*mut Handle, Handle, bool, Handle) -> i32,
    mlx_fast_scaled_dot_product_attention(
        *mut Handle, Handle, Handle, Handle, f32, *const c_char, Handle, Handle, bool, Handle
    ) -> i32,
}

struct Library(NonNull<c_void>);

impl Library {
    fn open(path: &Path) -> Result<Self> {
        ensure!(path.is_absolute(), "mlx-c path must be absolute");
        let path = CString::new(path.as_os_str().as_encoded_bytes())?;
        let library = unsafe { libc::dlopen(path.as_ptr(), libc::RTLD_NOW | libc::RTLD_LOCAL) };
        NonNull::new(library)
            .map(Self)
            .with_context(|| format!("load pinned mlx-c: {}", dl_error()))
    }

    fn symbol(&self, name: &CStr) -> Result<NonNull<c_void>> {
        NonNull::new(unsafe { libc::dlsym(self.0.as_ptr(), name.as_ptr()) })
            .with_context(|| format!("load {}: {}", name.to_string_lossy(), dl_error()))
    }
}

impl Drop for Library {
    fn drop(&mut self) {
        unsafe { libc::dlclose(self.0.as_ptr()) };
    }
}

fn dl_error() -> String {
    let error = unsafe { libc::dlerror() };
    if error.is_null() {
        return String::new();
    }
    unsafe { CStr::from_ptr(error) }
        .to_string_lossy()
        .into_owned()
}

struct Owned(Handle, unsafe extern "C" fn(Handle) -> i32);

impl Drop for Owned {
    fn drop(&mut self) {
        if !self.0.0.is_null() {
            unsafe { (self.1)(self.0) };
        }
    }
}

pub(crate) struct ShortSdpa {
    api: Api,
    stream: Owned,
    _library: Library,
}

impl ShortSdpa {
    pub(crate) fn load(path: &Path) -> Result<Self> {
        let library = Library::open(path)?;
        let api = Api::load(&library)?;
        {
            let mut version = Owned(Handle::EMPTY, api.mlx_string_free);
            ensure!(
                unsafe { (api.mlx_version)(&mut version.0) } == 0,
                "read mlx-c version"
            );
            let raw = unsafe { (api.mlx_string_data)(version.0) };
            let pinned = !raw.is_null() && unsafe { CStr::from_ptr(raw) } == c"0.32.4";
            ensure!(pinned, "short SDPA requires MLX 0.32.4");
        }
        let stream = Owned(
            unsafe { (api.mlx_default_gpu_stream_new)() },
            api.mlx_stream_free,
        );
        ensure!(!stream.0.0.is_null(), "open MLX GPU stream");
        Ok(Self {
            api,
            stream,
            _library: library,
        })
    }

    // The native command producing the shared buffers has already completed.
    pub(crate) fn dispatch(
        &self,
        [q, k, v, output]: [&Buffer; 4],
        rows: usize,
        prefix: usize,
    ) -> Result<()> {
        ensure!(
            (3..=8).contains(&rows) && rows + prefix <= 512,
            "unsupported short SDPA shape"
        );
        let q = self.input(q, [1, rows as i32, 32, 128])?;
        let k = self.input(k, [1, (rows + prefix) as i32, 2, 128])?;
        let v = self.input(v, [1, (rows + prefix) as i32, 2, 128])?;
        let api = &self.api;
        let mut attended = Owned(Handle::EMPTY, api.mlx_array_free);
        ensure!(
            unsafe {
                (api.mlx_fast_scaled_dot_product_attention)(
                    &mut attended.0,
                    q.0,
                    k.0,
                    v.0,
                    SCALE,
                    c"causal".as_ptr(),
                    Handle::EMPTY,
                    Handle::EMPTY,
                    false,
                    self.stream.0,
                )
            } == 0,
            "MLX short GQA SDPA"
        );
        let transposed = self.transpose(attended.0)?;
        let mut compact = Owned(Handle::EMPTY, api.mlx_array_free);
        ensure!(
            unsafe { (api.mlx_contiguous)(&mut compact.0, transposed.0, false, self.stream.0) }
                == 0,
            "compact MLX attention output"
        );
        ensure!(
            unsafe { (api.mlx_array_eval)(compact.0) } == 0,
            "evaluate MLX attention output"
        );
        let data = NonNull::new(unsafe { (api.mlx_array_data_bfloat16)(compact.0) }.cast_mut())
            .context("MLX attention BF16 readback")?;
        ensure!(
            output.length() == rows * 4096 * 2,
            "wrong short SDPA output buffer size"
        );
        unsafe {
            ptr::copy_nonoverlapping(
                data.as_ptr(),
                output.contents().as_ptr().cast(),
                rows * 4096,
            );
        }
        Ok(())
    }

    fn input(&self, buffer: &Buffer, shape: [i32; 4]) -> Result<Owned> {
        let scalars = shape.into_iter().product::<i32>() as usize;
        ensure!(
            buffer.length() >= scalars * 2,
            "incomplete short SDPA input"
        );
        const BFLOAT16: i32 = 12;
        let raw = unsafe {
            (self.api.mlx_array_new_data)(buffer.contents().as_ptr(), shape.as_ptr(), 4, BFLOAT16)
        };
        let input = Owned(raw, self.api.mlx_array_free);
        ensure!(!input.0.0.is_null(), "create MLX attention input");
        self.transpose(input.0)
    }

    fn transpose(&self, handle: Handle) -> Result<Owned> {
        let mut transposed = Owned(Handle::EMPTY, self.api.mlx_array_free);
        let axes = [0, 2, 1, 3];
        ensure!(
            unsafe {
                (self.api.mlx_transpose_axes)(
                    &mut transposed.0,
                    handle,
                    axes.as_ptr(),
                    axes.len(),
                    self.stream.0,
                )
            } == 0,
            "transpose MLX attention rows and heads"
        );
        Ok(transposed)
    }
}
