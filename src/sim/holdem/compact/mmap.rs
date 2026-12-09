/*! Zero-Copy Read-Only `mmap` Backing Storage for `LPCM0002` `.cbin` Files */

#[cfg(all(unix, target_endian = "little"))]
use std::fs::File;

#[cfg(all(unix, target_endian = "little"))]
use super::MAX_COMPACT_ENTRIES;
#[cfg(all(unix, target_endian = "little"))]
use crate::{PokerError, PokerResult, game::config::HOLDEM_NUM_ACTIONS};

#[cfg(all(unix, target_endian = "little"))]
#[derive(Debug)]
pub(super) struct MappedCompactBuf {
    ptr: std::ptr::NonNull<u8>,
    map_len: usize,
    hashes_offset: usize,
    probs_offset: usize,
    count: usize,
}

#[cfg(all(unix, target_endian = "little"))]
/* SAFETY: `MappedCompactBuf` owns a read-only `MAP_PRIVATE` mapping (`PROT_READ`) that is never
 * mutated through the lifetime of any shared `Arc<MappedCompactBuf>`, so cross-thread sharing is sound. */
unsafe impl Send for MappedCompactBuf {}
#[cfg(all(unix, target_endian = "little"))]
/* SAFETY: Concurrent read-only slice access over immutable memory is `Sync`. */
unsafe impl Sync for MappedCompactBuf {}

#[cfg(all(unix, target_endian = "little"))]
impl Drop for MappedCompactBuf {
    fn drop(&mut self) {
        /* SAFETY: `self.ptr` and `self.map_len` came directly from a successful `libc::mmap` call
         * and are unmapped exactly once when the last `Arc<MappedCompactBuf>` drops. */
        unsafe {
            let _ = libc::munmap(self.ptr.as_ptr().cast::<libc::c_void>(), self.map_len);
        }
    }
}

#[cfg(all(unix, target_endian = "little"))]
impl MappedCompactBuf {
    pub(super) fn new(
        file: &File,
        map_len: usize,
        hashes_offset: usize,
        probs_offset: usize,
        count: usize,
        path: &str,
    ) -> PokerResult<Self> {
        use std::os::unix::io::AsRawFd;

        if map_len == 0 || count == 0 || count > MAX_COMPACT_ENTRIES {
            return Err(PokerError::InvalidFormat {
                path: path.to_string(),
                detail: "invalid empty or oversized mmap compact region".into(),
            });
        }
        let hashes_bytes = count
            .checked_mul(std::mem::size_of::<u64>())
            .ok_or_else(|| PokerError::InvalidFormat {
                path: path.to_string(),
                detail: "hashes byte size overflow".into(),
            })?;
        let probs_bytes = count
            .checked_mul(std::mem::size_of::<[u16; HOLDEM_NUM_ACTIONS]>())
            .ok_or_else(|| PokerError::InvalidFormat {
                path: path.to_string(),
                detail: "probs byte size overflow".into(),
            })?;
        let end =
            probs_offset
                .checked_add(probs_bytes)
                .ok_or_else(|| PokerError::InvalidFormat {
                    path: path.to_string(),
                    detail: "compact payload offset overflow".into(),
                })?;
        if !hashes_offset.is_multiple_of(std::mem::align_of::<u64>())
            || !probs_offset.is_multiple_of(std::mem::align_of::<[u16; HOLDEM_NUM_ACTIONS]>())
            || hashes_offset.checked_add(hashes_bytes) != Some(probs_offset)
            || end > map_len
            || end > isize::MAX as usize
        {
            return Err(PokerError::InvalidFormat {
                path: path.to_string(),
                detail: "misaligned or truncated LPCM0002 payload".into(),
            });
        }

        /* SAFETY: Read-only private file mapping over a valid open descriptor of length `map_len`. */
        let raw_ptr = unsafe {
            libc::mmap(
                std::ptr::null_mut(),
                map_len,
                libc::PROT_READ,
                libc::MAP_PRIVATE,
                file.as_raw_fd(),
                0,
            )
        };
        if raw_ptr == libc::MAP_FAILED {
            return Err(PokerError::Io(std::io::Error::last_os_error()));
        }
        let Some(ptr) = std::ptr::NonNull::new(raw_ptr.cast::<u8>()) else {
            return Err(PokerError::InvalidFormat {
                path: path.to_string(),
                detail: "mmap returned null pointer".into(),
            });
        };
        if !(ptr.as_ptr() as usize).is_multiple_of(std::mem::align_of::<u64>()) {
            /* SAFETY: Clean up mapping before returning alignment error. */
            unsafe {
                let _ = libc::munmap(ptr.as_ptr().cast::<libc::c_void>(), map_len);
            }
            return Err(PokerError::InvalidFormat {
                path: path.to_string(),
                detail: "mmap base address lacks 8-byte alignment".into(),
            });
        }

        Ok(Self {
            ptr,
            map_len,
            hashes_offset,
            probs_offset,
            count,
        })
    }

    #[inline]
    pub(super) fn hashes(&self) -> &[u64] {
        /* SAFETY: `self.ptr + self.hashes_offset` is 8-byte aligned and valid for `self.count`
         * little-endian `u64` elements within immutable `MAP_PRIVATE` memory. */
        unsafe {
            let p = self.ptr.as_ptr().add(self.hashes_offset).cast::<u64>();
            std::slice::from_raw_parts(p, self.count)
        }
    }

    #[inline]
    pub(super) fn probs(&self) -> &[[u16; HOLDEM_NUM_ACTIONS]] {
        /* SAFETY: `self.ptr + self.probs_offset` is 2-byte aligned and valid for `self.count`
         * little-endian `[u16; 6]` arrays within immutable `MAP_PRIVATE` memory. */
        unsafe {
            let p = self
                .ptr
                .as_ptr()
                .add(self.probs_offset)
                .cast::<[u16; HOLDEM_NUM_ACTIONS]>();
            std::slice::from_raw_parts(p, self.count)
        }
    }
}
