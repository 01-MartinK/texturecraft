//! Decoding imported image resources (fills, alphas, stencils).

use craft_image_codecs::{ChannelLayout, CodecError, DecodeOptions, EncodeOptions, Format, Image, Limits, PngCompression, SampleType};
use image::ImageDecoder;

use crate::{FormatError, MAX_IMAGE_SIZE, Result};

/// Bytes of one decoded texel: RGBA as 32-bit floats
const RGBA_FLOAT_BYTES: u64 = std::mem::size_of::<[f32; 4]>() as u64;

/// A decoded image: RGBA as 0..1 floats in the file's own encoding (8/16-bit files stay
/// sRGB-encoded; `srgb` says so), row-major, top row first.
#[derive(Clone, Debug, PartialEq)]
pub struct DecodedImage {
    pub width: u32,
    pub height: u32,
    pub rgba: Vec<[f32; 4]>,
    /// True for 8/16-bit images (sRGB-encoded); false for float images (linear).
    pub srgb: bool,
}

/// Decode PNG, JPEG, TGA, TIFF, BMP, WEBP, EXR or HDR bytes. Only [`MAX_IMAGE_SIZE`] per edge
/// and the memory the decoded pixels need bound the image.
pub fn decode_image(bytes: &[u8]) -> Result<DecodedImage> {
    decode_image_within(bytes, u64::MAX)
}

/// [`decode_image`] for an image of at most `max_texels` (width × height), checked from the
/// header, before any pixel is decoded or allocated.
pub fn decode_image_within(bytes: &[u8], max_texels: u64) -> Result<DecodedImage> {
    if craft_image_codecs::detect(bytes) == Some(Format::Png) {
        return decode_png(bytes, Limits::new(MAX_IMAGE_SIZE, MAX_IMAGE_SIZE, max_texels, u64::MAX));
    }
    decode_image_with_limits(bytes, max_texels, image::Limits::no_limits())
}

/// Bytes per texel that decoding `bytes` holds at its peak, read from the header without decoding any
/// pixel: the decoder's native buffer (a PNG expands palette and sub-byte samples to whole bytes) is
/// alive while the RGBA float copy is built; an image the decoder already gives as RGBA floats is not
/// copied. Callers charge this per texel against Max RAM for file work, beside the file bytes.
pub fn decode_working_bytes_per_texel(bytes: &[u8]) -> Result<u64> {
    // A PNG the probe cannot read falls back to the general decoder's header, as `image_dimensions` does
    if craft_image_codecs::detect(bytes) == Some(Format::Png)
        && let Ok(model) = craft_image_codecs::png_probe::pixel_model(bytes)
    {
        return Ok(RGBA_FLOAT_BYTES + u64::from(model.bytes_per_pixel()));
    }

    // TGA has no magic signature; its decoder validates the header when no format was recognized
    let reader = image::ImageReader::new(std::io::Cursor::new(bytes))
        .with_guessed_format()
        .map_err(|error| FormatError::Malformed { kind: "image", msg: error.to_string() })?;
    let format = reader.format().unwrap_or(image::ImageFormat::Tga);
    let decoder = image::ImageReader::with_format(std::io::Cursor::new(bytes), format)
        .into_decoder()
        .map_err(|error| FormatError::Malformed { kind: "image", msg: error.to_string() })?;
    let native = decoder.color_type();
    if native == image::ColorType::Rgba32F {
        return Ok(RGBA_FLOAT_BYTES);
    }

    Ok(RGBA_FLOAT_BYTES + u64::from(native.bytes_per_pixel()))
}

/// The width and height an image file's header gives, read without decoding any pixel
pub fn image_dimensions(bytes: &[u8]) -> Result<(u32, u32)> {
    if craft_image_codecs::detect(bytes) == Some(Format::Png)
        && let Ok((width, height, _)) = craft_image_codecs::png_probe::header(bytes)
    {
        return Ok((width, height));
    }

    // TGA has no magic signature; its decoder validates the header when no format was recognized
    let reader = image::ImageReader::new(std::io::Cursor::new(bytes))
        .with_guessed_format()
        .map_err(|error| FormatError::Malformed { kind: "image", msg: error.to_string() })?;
    let format = reader.format().unwrap_or(image::ImageFormat::Tga);
    image::ImageReader::with_format(std::io::Cursor::new(bytes), format)
        .into_dimensions()
        .map_err(|error| FormatError::Malformed { kind: "image", msg: error.to_string() })
}

/// Error unless a `width` × `height` image of RGBA floats can be addressed in memory
fn check_addressable(width: u32, height: u32) -> Result<usize> {
    let texels = u64::from(width) * u64::from(height);
    texels
        .checked_mul(RGBA_FLOAT_BYTES)
        .and_then(|bytes| usize::try_from(bytes).ok())
        .and_then(|_| usize::try_from(texels).ok())
        .ok_or_else(|| FormatError::TooLarge(format!("Not enough memory for a {width} x {height} image")))
}

fn decode_png(bytes: &[u8], limits: Limits) -> Result<DecodedImage> {
    if let Ok((width, height, _)) = craft_image_codecs::png_probe::header(bytes) {
        if width == 0 || height == 0 || width > MAX_IMAGE_SIZE || height > MAX_IMAGE_SIZE {
            return Err(FormatError::TooLarge(format!("image is {width}x{height} (limit {MAX_IMAGE_SIZE})")));
        }
        if u64::from(width) * u64::from(height) > limits.max_pixels {
            return Err(FormatError::TooLarge(format!("image is {width}x{height}, more than {} texels", limits.max_pixels)));
        }
        check_addressable(width, height)?;
    }
    let options = DecodeOptions { limits, keep_orientation: true };
    let png = crate::guard("image", || {
        craft_image_codecs::decode_as_with(Format::Png, bytes, &options).map_err(|error| match error {
            CodecError::LimitExceeded(message) => FormatError::TooLarge(message),
            error => crate::malformed("image", error),
        })
    })?;
    let layout = png.layout();
    let (green, blue, alpha) = match layout {
        ChannelLayout::Gray => (0, 0, None),
        ChannelLayout::GrayA => (0, 0, Some(1)),
        ChannelLayout::Rgb => (1, 2, None),
        ChannelLayout::Rgba => (1, 2, Some(3)),
        _ => return Err(crate::malformed("image", "unexpected PNG channel layout")),
    };
    let (read_sample, max): (fn(&[u8]) -> f32, f32) = match png.sample_type() {
        SampleType::U8 => (|bytes| f32::from(bytes[0]), f32::from(u8::MAX)),
        SampleType::U16 => (|bytes| f32::from(u16::from_ne_bytes([bytes[0], bytes[1]])), f32::from(u16::MAX)),
        _ => return Err(crate::malformed("image", "unexpected PNG sample type")),
    };
    // Match the previous decoder's cast: gray expansion multiplies by the reciprocal,
    // and direct RGB and RGBA casts divide. Gray16 cache/reload relies on the exact values.
    let reciprocal = 1.0 / max;
    let sample_bytes = png.sample_type().bytes();
    let pixels = png.data().chunks_exact(layout.channels() * sample_bytes);
    let mut rgba = Vec::new();
    rgba.try_reserve_exact(pixels.len()).map_err(|error| FormatError::TooLarge(error.to_string()))?;
    rgba.extend(pixels.map(|pixel| {
        let at = |channel: usize| {
            let sample = read_sample(&pixel[channel * sample_bytes..]);
            if layout.is_gray() { sample * reciprocal } else { sample / max }
        };
        [at(0), at(green), at(blue), alpha.map_or(1.0, at)]
    }));
    Ok(DecodedImage { width: png.width(), height: png.height(), rgba, srgb: true })
}

/// Decode a cook output under both its declared dimensions and decoder allocation budget.
pub fn decode_cooked_image(bytes: &[u8], size: [u32; 2], max_decoder_bytes: u64) -> Result<DecodedImage> {
    let [width, height] = size;
    let texels = u64::from(width) * u64::from(height);
    if craft_image_codecs::detect(bytes) == Some(Format::Png) {
        let limits = Limits::new(width.min(MAX_IMAGE_SIZE), height.min(MAX_IMAGE_SIZE), texels, max_decoder_bytes);
        return decode_png(bytes, limits);
    }
    let mut limits = image::Limits::default();
    limits.max_alloc = Some(max_decoder_bytes);
    limits.max_image_width = Some(width);
    limits.max_image_height = Some(height);
    decode_image_with_limits(bytes, texels, limits)
}

fn decode_image_with_limits(bytes: &[u8], max_texels: u64, limits: image::Limits) -> Result<DecodedImage> {
    let mut reader = image::ImageReader::new(std::io::Cursor::new(bytes))
        .with_guessed_format()
        .map_err(|error| FormatError::Malformed { kind: "image", msg: error.to_string() })?;

    // TGA has no magic signature; its decoder validates the header when no format was recognized
    let format = reader.format().unwrap_or(image::ImageFormat::Tga);
    reader.set_format(format);
    reader.limits(limits);

    let (width, height) = image::ImageReader::with_format(std::io::Cursor::new(bytes), format)
        .into_dimensions()
        .map_err(|error| FormatError::Malformed { kind: "image", msg: error.to_string() })?;
    if width == 0 || height == 0 || width > MAX_IMAGE_SIZE || height > MAX_IMAGE_SIZE {
        return Err(FormatError::TooLarge(format!("image is {width}x{height} (limit {MAX_IMAGE_SIZE})")));
    }

    if u64::from(width) * u64::from(height) > max_texels {
        return Err(FormatError::TooLarge(format!("image is {width}x{height}, more than {max_texels} texels")));
    }
    let texels = check_addressable(width, height)?;

    let image = crate::guard("image", || reader.decode().map_err(|error| FormatError::Malformed { kind: "image", msg: error.to_string() }))?;

    // The float copy below cannot fail gracefully, so make sure its memory can be had first (an
    // image already in RGBA floats is not copied)
    if !matches!(image, image::DynamicImage::ImageRgba32F(_)) {
        let mut float_copy: Vec<[f32; 4]> = Vec::new();
        float_copy.try_reserve_exact(texels).map_err(|_| FormatError::TooLarge(format!("Not enough memory for a {width} x {height} image")))?;
    }
    let srgb = !matches!(image, image::DynamicImage::ImageRgb32F(_) | image::DynamicImage::ImageRgba32F(_));
    let float_image = image.into_rgba32f();
    let (width, height) = float_image.dimensions();

    // Reuse the float buffer when its allocation can be represented as RGBA pixels
    let rgba = match bytemuck::allocation::try_cast_vec(float_image.into_raw()) {
        Ok(rgba) => rgba,
        Err((_, samples)) => {
            let mut rgba = Vec::new();
            rgba.try_reserve_exact(samples.len() / 4).map_err(|error| FormatError::TooLarge(error.to_string()))?;
            rgba.extend_from_slice(samples.as_chunks::<4>().0);
            rgba
        }
    };

    Ok(DecodedImage { width, height, rgba, srgb })
}

/// PNG bytes of an `rgb` (sRGB) image whose alpha is `coverage` (`width × height`, top row first):
/// drawn text as an image resource.
pub fn coverage_png(width: u32, height: u32, coverage: &[u8], rgb: [u8; 3]) -> Result<Vec<u8>> {
    // Resource callers may supply a larger coverage buffer. Encode just the given extent.
    let coverage = usize::try_from(u64::from(width) * u64::from(height))
        .ok()
        .and_then(|count| coverage.get(..count))
        .ok_or_else(|| FormatError::Invalid(format!("{} coverage values for {width}x{height}", coverage.len())))?;
    let bytes = coverage.len().checked_mul(4).ok_or_else(|| FormatError::Invalid(format!("RGBA buffer does not fit {width}x{height}")))?;
    let mut rgba = Vec::new();
    rgba.try_reserve_exact(bytes).map_err(|error| FormatError::Invalid(error.to_string()))?;
    rgba.extend(coverage.iter().flat_map(|&alpha| [rgb[0], rgb[1], rgb[2], alpha]));
    let image = Image::from_u8(width, height, ChannelLayout::Rgba, rgba).map_err(|error| FormatError::Invalid(error.to_string()))?;
    encode_resource_png(&image)
}

/// 16-bit single-channel PNG bytes of `values` (0..1, `width × height`, top row first): one map
/// split out of a packed image, or an inverted one.
pub fn gray16_png(width: u32, height: u32, values: impl Iterator<Item = f32>) -> Result<Vec<u8>> {
    encode_resource_png(&gray16_image(width, height, values)?)
}

/// A single-channel PNG and its decoded pixels, quantized identically to a saved/reloaded image.
pub fn gray16_resource(width: u32, height: u32, values: impl Iterator<Item = f32>) -> Result<(Vec<u8>, DecodedImage)> {
    let image = gray16_image(width, height, values)?;
    let png = encode_resource_png(&image)?;
    let mut rgba = Vec::new();
    rgba.try_reserve_exact(image.data().len() / 2).map_err(|error| FormatError::TooLarge(error.to_string()))?;
    rgba.extend(image.data().as_chunks::<2>().0.iter().map(|bytes| {
        // Match image's integer-to-float expansion so reload is bit-identical
        const GRAY16_TO_FLOAT: f32 = 1.0 / u16::MAX as f32;
        let value = f32::from(u16::from_ne_bytes(*bytes)) * GRAY16_TO_FLOAT;
        [value, value, value, 1.0]
    }));

    Ok((png, DecodedImage { width, height, rgba, srgb: true }))
}

/// A 16-bit RGBA PNG of `samples` (red, green, blue and alpha per pixel, `width × height`, top row first) and its decoded pixels, as reloading it gives them: one channel of a flattened folder
pub fn rgba16_resource(width: u32, height: u32, samples: &[u16]) -> Result<(Vec<u8>, DecodedImage)> {
    if width == 0 || height == 0 || width > MAX_IMAGE_SIZE || height > MAX_IMAGE_SIZE {
        return Err(FormatError::TooLarge(format!("image is {width}x{height} (limit {MAX_IMAGE_SIZE})")));
    }

    let image = Image::from_u16(width, height, ChannelLayout::Rgba, samples).map_err(|error| FormatError::Invalid(error.to_string()))?;
    let png = encode_resource_png(&image)?;

    // Divide as the PNG decoder does for RGBA, so reload is bit-identical
    let mut rgba = Vec::new();
    rgba.try_reserve_exact(samples.len() / 4).map_err(|error| FormatError::TooLarge(error.to_string()))?;
    rgba.extend(samples.as_chunks::<4>().0.iter().map(|pixel| pixel.map(|sample| f32::from(sample) / f32::from(u16::MAX))));
    Ok((png, DecodedImage { width, height, rgba, srgb: true }))
}

fn encode_resource_png(image: &Image) -> Result<Vec<u8>> {
    let options = EncodeOptions { png_compression: PngCompression::Fast, ..EncodeOptions::default() };
    craft_image_codecs::encode(image, Format::Png, &options).map_err(|error| FormatError::Invalid(error.to_string()))
}

fn gray16_image(width: u32, height: u32, values: impl Iterator<Item = f32>) -> Result<Image> {
    let texels = u64::from(width) * u64::from(height);
    if width == 0 || height == 0 || width > MAX_IMAGE_SIZE || height > MAX_IMAGE_SIZE {
        return Err(FormatError::TooLarge(format!("image is {width}x{height} (limit {MAX_IMAGE_SIZE})")));
    }

    let expected = usize::try_from(texels).map_err(|_| FormatError::TooLarge(format!("image is {width}x{height}")))?;
    // Build the shared image's native-endian buffer directly to avoid a second copy of the samples.
    let mut data = Vec::new();
    data.try_reserve_exact(expected.saturating_mul(2)).map_err(|error| FormatError::TooLarge(error.to_string()))?;
    let mut values = values;
    data.extend(values.by_ref().take(expected).flat_map(|value| {
        let sample = if value.is_finite() { (value.clamp(0.0, 1.0) * f32::from(u16::MAX)).round() as u16 } else { 0 };
        sample.to_ne_bytes()
    }));

    // One more pixel is a count mismatch; it is detected without appending it to the buffer
    let count_mismatch = || FormatError::Invalid(format!("pixel count does not match {width}x{height}"));
    if data.len() == expected.saturating_mul(2) && values.next().is_some() {
        return Err(count_mismatch());
    }
    Image::from_raw(width, height, ChannelLayout::Gray, SampleType::U16, data).map_err(|_| count_mismatch())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn decodes_png_and_rejects_garbage() {
        let mut png = Vec::new();
        let image = image::RgbaImage::from_fn(4, 2, |x, _| image::Rgba([x as u8 * 60, 0, 0, 255]));
        image.write_to(&mut std::io::Cursor::new(&mut png), image::ImageFormat::Png).unwrap();

        let decoded = decode_image(&png).unwrap();

        assert_eq!((decoded.width, decoded.height), (4, 2));
        assert!(decoded.srgb);
        assert!((decoded.rgba[1][0] - 60.0 / 255.0).abs() < 1e-3);
        assert!(decode_image(b"not an image").is_err());
        assert!(decode_image(&png[..png.len() / 2]).is_err());

        let text = decode_image(&coverage_png(2, 1, &[0, 255], [255; 3]).unwrap()).unwrap();

        assert_eq!(text.rgba, vec![[1.0, 1.0, 1.0, 0.0], [1.0; 4]]);
        assert!(coverage_png(2, 2, &[0], [255; 3]).is_err());
    }

    #[test]
    fn coverage_png_preserves_rgba8_samples_and_ignores_excess_coverage() {
        let coverage = [0, 17, 128, 255, 231];
        let png = coverage_png(2, 2, &coverage, [19, 83, 207]).unwrap();
        let decoded = image::load_from_memory_with_format(&png, image::ImageFormat::Png).unwrap();

        assert_eq!(decoded.color(), image::ColorType::Rgba8);
        let rgba = decoded.as_rgba8().unwrap();
        assert_eq!(rgba.dimensions(), (2, 2));
        assert_eq!(rgba.as_raw(), &[19, 83, 207, 0, 19, 83, 207, 17, 19, 83, 207, 128, 19, 83, 207, 255]);
        assert!(matches!(coverage_png(2, 2, &coverage[..3], [19, 83, 207]), Err(FormatError::Invalid(_))));
    }

    #[test]
    fn gray16_png_preserves_asymmetric_samples_in_row_order() {
        let samples = [0x0001u16, 0x0100, 0x1234, 0xabcd, 0xff00, 0xffff];
        let values = samples.into_iter().map(|value| f32::from(value) / f32::from(u16::MAX));
        let png = gray16_png(3, 2, values).unwrap();
        let decoded = image::load_from_memory_with_format(&png, image::ImageFormat::Png).unwrap();

        assert_eq!(decoded.color(), image::ColorType::L16);
        let gray = decoded.as_luma16().unwrap();
        assert_eq!(gray.dimensions(), (3, 2));
        assert_eq!(gray.as_raw(), &samples);
    }

    #[test]
    fn coverage_png_preserves_samples_above_four_mebibytes() {
        let (width, height) = (1024u32, 1025u32);
        let coverage: Vec<u8> = (0..width * height).map(|index| ((index * 37 + index / width) % 256) as u8).collect();
        // Exercise the shared encoder's parallel path, selected by raw image byte count.
        assert!(coverage.len() * 4 > 4 << 20);
        let png = coverage_png(width, height, &coverage, [23, 97, 211]).unwrap();
        let decoded = image::load_from_memory_with_format(&png, image::ImageFormat::Png).unwrap();

        assert_eq!(decoded.color(), image::ColorType::Rgba8);
        let rgba = decoded.as_rgba8().unwrap();
        assert_eq!(rgba.dimensions(), (width, height));
        for (index, (pixel, alpha)) in rgba.pixels().zip(&coverage).enumerate() {
            assert_eq!(pixel.0, [23, 97, 211, *alpha], "pixel {index}");
        }
    }

    #[test]
    fn gray16_round_trips_and_rejects_a_wrong_count() {
        let png = gray16_png(2, 1, [0.0, 1.0].into_iter()).unwrap();
        let decoded = decode_image(&png).unwrap();
        assert_eq!((decoded.width, decoded.height), (2, 1));
        assert_eq!((decoded.rgba[0][0], decoded.rgba[1][0]), (0.0, 1.0));
        assert!(gray16_png(2, 2, [0.5].into_iter()).is_err());

        // NaN becomes 0, out-of-range values clamp
        let decoded = decode_image(&gray16_png(3, 1, [f32::NAN, 9.0, -9.0].into_iter()).unwrap()).unwrap();
        assert_eq!((decoded.rgba[0][0], decoded.rgba[1][0], decoded.rgba[2][0]), (0.0, 1.0, 0.0));
    }

    #[test]
    fn generated_resource_matches_reload_for_every_gray16_value() {
        let values = (0..=u16::MAX).map(|value| f32::from(value) / f32::from(u16::MAX));

        let (png, decoded) = gray16_resource(256, 256, values).unwrap();

        let reloaded = decode_image(&png).unwrap();
        assert_eq!((decoded.width, decoded.height, decoded.srgb), (reloaded.width, reloaded.height, reloaded.srgb));
        for (index, (cached, saved)) in decoded.rgba.iter().zip(&reloaded.rgba).enumerate() {
            assert_eq!(cached, saved, "pixel {index}");
        }
        let extremes = [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, -1.0, 2.0, 0.5];
        let (png, decoded) = gray16_resource(6, 1, extremes.into_iter()).unwrap();

        let reloaded = decode_image(&png).unwrap();
        assert_eq!((decoded.width, decoded.height, decoded.srgb), (reloaded.width, reloaded.height, reloaded.srgb));
        for (index, (cached, saved)) in decoded.rgba.iter().zip(&reloaded.rgba).enumerate() {
            assert_eq!(cached, saved, "pixel {index}");
        }
        assert!(gray16_resource(2, 1, [0.5].into_iter()).is_err());
    }

    #[test]
    fn generated_rgba16_resource_matches_reload_for_every_sample_value() {
        // Every value in each of red, green, blue and alpha, with gray pixels as scalar channels write them
        let mixed = (0..=u16::MAX).flat_map(|value| [value, value.wrapping_add(1), value.wrapping_add(2), value.wrapping_mul(3)]);
        let gray = (0..=u16::MAX).flat_map(|value| [value, value, value, u16::MAX - value]);
        let samples: Vec<u16> = mixed.chain(gray).collect();

        let (png, decoded) = rgba16_resource(512, 256, &samples).unwrap();

        let reloaded = decode_image(&png).unwrap();
        assert_eq!((decoded.width, decoded.height, decoded.srgb), (reloaded.width, reloaded.height, reloaded.srgb));
        for (index, (cached, saved)) in decoded.rgba.iter().zip(&reloaded.rgba).enumerate() {
            assert_eq!(cached, saved, "pixel {index}");
        }
        assert!(rgba16_resource(2, 1, &[0; 4]).is_err(), "too few samples for the size");
    }

    #[test]
    fn gray16_stops_after_one_excess_pixel() {
        let mut pixels_read = 0;
        let values = std::iter::from_fn(|| {
            pixels_read += 1;
            assert!(pixels_read <= 2, "iterator must stop after the first excess pixel");
            Some(0.5)
        });

        assert!(gray16_png(1, 1, values).is_err());
    }

    #[test]
    fn decode_working_bytes_follow_the_native_pixel_size() {
        let encode = |pixels: image::DynamicImage, format| {
            let mut bytes = Vec::new();
            pixels.write_to(&mut std::io::Cursor::new(&mut bytes), format).unwrap();
            bytes
        };
        let gray8 = encode(image::DynamicImage::ImageLuma8(image::GrayImage::new(4, 4)), image::ImageFormat::Png);
        let rgba8 = encode(image::DynamicImage::ImageRgba8(image::RgbaImage::new(4, 4)), image::ImageFormat::Png);
        let rgba16 = encode(image::DynamicImage::ImageRgba16(image::ImageBuffer::new(4, 4)), image::ImageFormat::Png);
        let rgba8_tga = encode(image::DynamicImage::ImageRgba8(image::RgbaImage::new(4, 4)), image::ImageFormat::Tga);

        let [gray8, rgba8, rgba16, rgba8_tga] = [gray8, rgba8, rgba16, rgba8_tga].map(|file| decode_working_bytes_per_texel(&file).unwrap());

        // The native buffer is alive beside the float copy, so a wider file costs more per texel
        assert!(RGBA_FLOAT_BYTES < gray8 && gray8 < rgba8 && rgba8 < rgba16);
        assert_eq!(rgba8_tga, rgba8, "the same native pixels cost the same in another format");
    }

    #[test]
    fn tga_without_a_magic_signature_decodes_within_the_texel_budget() {
        let mut bytes = Vec::new();
        image::RgbaImage::from_pixel(4, 4, image::Rgba([128, 51, 255, 255])).write_to(&mut std::io::Cursor::new(&mut bytes), image::ImageFormat::Tga).unwrap();

        let image = decode_image_within(&bytes, 16).unwrap();

        assert_eq!((image.width, image.height), (4, 4));
        assert!((image.rgba[0][1] - 0.2).abs() < 1e-6);
        assert!(image.srgb);

        let header = &bytes[..18];

        assert!(matches!(decode_image_within(header, 15), Err(FormatError::TooLarge(_))));
        assert!(decode_image(header).is_err());
    }

    #[test]
    fn decoding_within_a_texel_limit_refuses_big_images_from_the_header() {
        let png = {
            let mut bytes = Vec::new();
            image::RgbImage::from_pixel(8, 8, image::Rgb([1, 2, 3])).write_to(&mut std::io::Cursor::new(&mut bytes), image::ImageFormat::Png).unwrap();
            bytes
        };

        assert_eq!(decode_image_within(&png, 64).unwrap().width, 8);
        assert!(matches!(decode_image_within(&png, 63), Err(FormatError::TooLarge(_))));
        assert!(decode_image(&png).is_ok());
    }

    #[test]
    fn imported_and_cooked_png_keeps_color_under_alpha_and_integer_precision() {
        use image::ImageEncoder;

        let rgba = image::DynamicImage::ImageRgba8(
            image::RgbaImage::from_raw(2, 2, vec![61, 113, 173, 0, 37, 103, 237, 81, 34, 99, 5, 193, 89, 211, 239, 255]).unwrap(),
        );
        let gray_alpha = image::DynamicImage::ImageLumaA16(image::ImageBuffer::from_raw(2, 2, vec![1234, 0, 1, 27, 0xabcd, 60211, 0xffff, 0xffff]).unwrap());
        let rgb =
            image::DynamicImage::ImageRgb16(image::ImageBuffer::from_raw(2, 2, vec![0, 19, 256, 17, 1_235, 89, 0xabcd, 1_024, 65_534, 0, 1, 65_535]).unwrap());
        for pixels in [rgba, gray_alpha, rgb] {
            let mut png = Vec::new();
            let mut encoder = image::codecs::png::PngEncoder::new(&mut png);
            // A generated TIFF Orientation=6 tag. Cooked data maps stay in stored row order.
            let exif = b"II\x2a\0\x08\0\0\0\x01\0\x12\x01\x03\0\x01\0\0\0\x06\0\0\0\0\0\0\0";
            encoder.set_exif_metadata(exif.to_vec()).unwrap();
            encoder.write_image(pixels.as_bytes(), 2, 2, pixels.color().into()).unwrap();
            let expected = pixels.into_rgba32f();
            let imported = decode_image_within(&png, 4).unwrap();
            assert_eq!((imported.width, imported.height), (2, 2));
            assert!(imported.srgb);
            assert_eq!(imported.rgba, expected.into_raw().as_chunks::<4>().0);
            assert_eq!(decode_cooked_image(&png, [2, 2], 1 << 20).unwrap(), imported);
        }
    }

    #[test]
    fn cooked_png_checks_reported_sides_and_decoder_allowance() {
        let mut png = Vec::new();
        image::RgbaImage::from_pixel(8, 2, image::Rgba([3, 47, 187, 0])).write_to(&mut std::io::Cursor::new(&mut png), image::ImageFormat::Png).unwrap();
        let header = &png[..33];
        // Each report allows 16 texels but falls short on an individual axis.
        for size in [[4, 4], [16, 1]] {
            for data in [png.as_slice(), header] {
                assert!(matches!(decode_cooked_image(data, size, 1 << 20), Err(FormatError::TooLarge(_))));
            }
        }
        assert!(matches!(decode_cooked_image(header, [8, 2], 1 << 20), Err(FormatError::Malformed { .. })));
        assert!(matches!(decode_cooked_image(&png, [8, 2], 8 * 2 * 4 - 1), Err(FormatError::TooLarge(_))));
        let valid = decode_cooked_image(&png, [8, 2], 1 << 20).unwrap();
        assert_eq!([valid.width, valid.height], [8, 2]);
    }

    #[test]
    fn png_import_checks_texels_before_requiring_the_pixel_payload() {
        let png = coverage_png(4, 3, &[255; 12], [13, 27, 83]).unwrap();
        // PNG signature followed by a complete IHDR (length, type, 13-byte data and CRC).
        let header = &png[..33];
        assert!(matches!(decode_image_within(header, 11), Err(FormatError::TooLarge(_))));
        assert!(matches!(decode_image_within(header, 12), Err(FormatError::Malformed { .. })));
        assert!(decode_image_within(&png, 12).is_ok());
    }

    #[test]
    fn the_default_decoder_takes_images_beyond_the_old_resource_texel_budget() {
        // 16384 × 4097 is above the 8192² texels an image resource once allowed
        let mut header = [0u8; 18];
        header[2] = 2;
        header[12..14].copy_from_slice(&16_384u16.to_le_bytes());
        header[14..16].copy_from_slice(&4_097u16.to_le_bytes());
        header[16] = 24;

        // The size is accepted, so only the missing pixels fail
        assert!(matches!(decode_image(&header), Err(FormatError::Malformed { .. })));
    }
}
