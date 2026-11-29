"""Bench-only proof of the product branch taken by each logical DELETE stream."""
from pathlib import Path
import sys

path=Path(sys.argv[1]); source=path.read_text()
markers=[
    ('        if self.native_http_throttling {\n            let delete = Arc::clone(&self.delete);', '        if self.native_http_throttling {\n            B4_NATIVE.fetch_add(1, std::sync::atomic::Ordering::Relaxed);\n            let delete = Arc::clone(&self.delete);'),
    ('        // Generic stores do not expose their request boundaries.', '        B4_GENERIC.fetch_add(1, std::sync::atomic::Ordering::Relaxed);\n        // Generic stores do not expose their request boundaries.'),
]
for old,new in markers:
    assert source.count(old)==1
    source=source.replace(old,new)

source+="""
static B4_GENERIC: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
static B4_NATIVE: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

#[doc(hidden)]
pub fn b4_measured_delete_route_counts() -> [usize; 2] {
    [B4_GENERIC.load(std::sync::atomic::Ordering::Relaxed), B4_NATIVE.load(std::sync::atomic::Ordering::Relaxed)]
}
"""
source+="""
#[doc(hidden)]
pub fn b4_linked_throttle_source() -> &'static [u8] {
    include_bytes!("throttle.rs")
}
"""
path.write_text(source)
