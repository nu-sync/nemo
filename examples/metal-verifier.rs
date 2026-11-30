//! Replay one captured Nemotron NVFP4 verifier projection directly through Metal.
use anyhow::{Context, Result, bail, ensure};
use objc2_foundation::NSString;
use objc2_metal::*;
use std::{fs, path::Path, ptr::NonNull};

fn main() -> Result<()> {
    let directory = std::env::args_os()
        .nth(1)
        .context("expected a projection fixture directory")?;
    let directory = Path::new(&directory).canonicalize()?;
    let device = MTLCreateSystemDefaultDevice().context("Metal unavailable")?;
    ensure!(
        device.name().to_string() == "Apple M5 Max",
        "requires M5 Max"
    );
    let source = fs::read_to_string(directory.join("projection.metal"))?;
    let options = MTLCompileOptions::new();
    options.setLanguageVersion(MTLLanguageVersion::Version4_0);
    // Fast math changed BF16 results on captured verifier inputs.
    options.setMathMode(MTLMathMode::Safe);
    let library = device
        .newLibraryWithSource_options_error(&NSString::from_str(&source), Some(&options))
        .map_err(|e| anyhow::anyhow!("{e}"))?;
    let kernel = library
        .newFunctionWithName(&NSString::from_str("project"))
        .context("missing project kernel")?;
    let pipeline = device
        .newComputePipelineStateWithFunction_error(&kernel)
        .map_err(|e| anyhow::anyhow!("{e}"))?;
    let input_size = usize::try_from(fs::metadata(directory.join("x"))?.len())?;
    let expected = fs::read(directory.join("expected"))?;
    let width: usize = fs::read_to_string(directory.join("width"))?.parse()?;
    let k = match width {
        1856 => 2688,
        2688 => 1856,
        _ => bail!("unsupported output width"),
    };
    let rows = input_size / (2 * k);
    ensure!(
        rows > 0
            && rows <= 8192
            && input_size == rows * 2 * k
            && expected.len() == rows * width * 2,
        "invalid fixture dimensions"
    );
    let queue = device.newCommandQueue().context("command queue")?;
    let command = queue.commandBuffer().context("command buffer")?;
    let encoder = command.computeCommandEncoder().context("compute encoder")?;
    encoder.setComputePipelineState(&pipeline);
    let options = MTLResourceOptions::StorageModeShared;
    let mut buffers = Vec::new();
    for (i, (name, size)) in [
        ("x", input_size),
        ("w", 128 * k * width / 2),
        ("scales", 128 * k * width / 16),
        ("factor", 512),
        ("offsets", 512),
    ]
    .into_iter()
    .enumerate()
    {
        let bytes = fs::read(directory.join(name))?;
        ensure!(bytes.len() == size, "invalid {name} length");
        if name == "offsets" {
            let offsets: Vec<_> = bytes
                .chunks_exact(4)
                .map(|b| u32::from_le_bytes(b.try_into().unwrap()))
                .collect();
            ensure!(
                offsets[0] == 0 && offsets.is_sorted() && offsets[127] as usize <= rows,
                "invalid offsets"
            );
        }
        // Metal copies the initialized bytes before returning.
        let buffer = unsafe {
            device.newBufferWithBytes_length_options(
                NonNull::new(bytes.as_ptr().cast_mut().cast()).unwrap(),
                size,
                options,
            )
        }
        .context("input buffer")?;
        unsafe { encoder.setBuffer_offset_atIndex(Some(&buffer), 0, i) };
        buffers.push(buffer);
    }
    let output = device
        .newBufferWithLength_options(expected.len(), options)
        .context("output buffer")?;
    unsafe { encoder.setBuffer_offset_atIndex(Some(&output), 0, 5) };
    let row_count = rows as i32;
    unsafe { encoder.setBytes_length_atIndex(NonNull::from(&row_count).cast(), 4, 6) };
    let size = |width, height, depth| MTLSize {
        width,
        height,
        depth,
    };
    encoder.dispatchThreadgroups_threadsPerThreadgroup(
        size(width / 64, rows.min(rows.div_ceil(32) + 127), 1),
        size(32, 2, 2),
    );
    encoder.endEncoding();
    command.commit();
    command.waitUntilCompleted();
    if let Some(error) = command.error() {
        bail!("GPU execution: {error}");
    }
    // Shared output is CPU-readable once the command buffer completes.
    let actual = unsafe {
        std::slice::from_raw_parts(output.contents().as_ptr().cast::<u8>(), expected.len())
    };
    ensure!(
        actual == expected,
        "GPU result differs from the MLX reference"
    );
    println!(
        "{rows} x {k} -> {width}: {} BF16 values matched",
        expected.len() / 2
    );
    Ok(())
}
