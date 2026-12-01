const PCM48_MONO: [u8; 16] = [1, 0, 1, 0, 128, 187, 0, 0, 0, 119, 1, 0, 2, 0, 16, 0];

pub fn pcm48(wav: &[u8]) -> Option<&[u8]> {
    if wav.get(..4)? != b"RIFF" || wav.get(8..12)? != b"WAVE" {
        return None;
    }
    let size = u32::from_le_bytes(wav[4..8].try_into().ok()?) as usize;
    let mut chunks = wav.get(12..size.checked_add(8)?)?;
    let mut format = false;
    let mut pcm = None;
    while !chunks.is_empty() {
        let tag = chunks.get(..4)?;
        let size = u32::from_le_bytes(chunks.get(4..8)?.try_into().ok()?) as usize;
        let end = 8usize.checked_add(size)?;
        let content = chunks.get(8..end)?;
        match tag {
            b"fmt " if !format && content.starts_with(&PCM48_MONO) => format = true,
            b"fmt " => return None,
            b"data" if pcm.is_none() && size != 0 && size.is_multiple_of(2) => pcm = Some(content),
            b"data" => return None,
            _ => {}
        }
        // PCM data has even length, but auxiliary RIFF chunks use a padding byte.
        chunks = chunks.get(end.checked_add(size % 2)?..)?;
    }
    pcm.filter(|_| format)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn wav(chunks: &[(&[u8; 4], &[u8])]) -> Vec<u8> {
        let mut body = b"WAVE".to_vec();
        for (tag, bytes) in chunks {
            body.extend_from_slice(*tag);
            body.extend_from_slice(&(bytes.len() as u32).to_le_bytes());
            body.extend_from_slice(bytes);
            if bytes.len() % 2 != 0 {
                body.push(0);
            }
        }
        [
            b"RIFF".as_slice(),
            &(body.len() as u32).to_le_bytes(),
            &body,
        ]
        .concat()
    }

    #[test]
    fn reads_pcm_after_a_padded_riff_chunk() {
        let bytes = wav(&[(b"fmt ", &PCM48_MONO), (b"JUNK", &[1]), (b"data", &[42, 0])]);
        assert_eq!(pcm48(&bytes), Some(&[42, 0][..]));
    }

    #[test]
    fn truncated_or_unsupported_recordings_decline() {
        let valid = wav(&[(b"fmt ", &PCM48_MONO), (b"data", &[42, 0])]);
        for length in 0..valid.len() {
            assert_eq!(pcm48(&valid[..length]), None);
        }

        let mut other_rate = PCM48_MONO;
        other_rate[4..8].copy_from_slice(&16000u32.to_le_bytes());
        assert_eq!(
            pcm48(&wav(&[(b"fmt ", &other_rate), (b"data", &[42, 0])])),
            None
        );
        assert_eq!(pcm48(&wav(&[(b"fmt ", &PCM48_MONO), (b"data", &[])])), None);
    }
}
