// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors
use futures::task::AtomicWaker;
use lance_core::Result;
use lance_io::{object_writer::WriteResult, traits::Writer};
use std::{
    io,
    pin::Pin,
    sync::{
        Arc,
        atomic::{AtomicU8, AtomicUsize, Ordering::SeqCst},
    },
    task::{Context, Poll},
    time::Duration,
};
use tokio::{io::AsyncWrite, sync::Notify};

#[derive(Default)]
pub(super) struct Gate {
    // 0 waits; 1 releases; 2 injects a terminal write error.
    action: AtomicU8,
    pub(super) accepted: AtomicUsize,
    entered: Notify,
    waker: AtomicWaker,
}
impl Gate {
    pub(super) fn release(&self, fail: bool) {
        self.action.store(if fail { 2 } else { 1 }, SeqCst);
        self.waker.wake();
    }
    pub(super) async fn wait(&self) {
        tokio::time::timeout(Duration::from_secs(10), self.entered.notified())
            .await
            .expect("sink did not reach the partial-write boundary");
    }
}
pub(super) struct GateWriter {
    inner: Box<dyn Writer>,
    gate: Arc<Gate>,
    until: usize,
    stop_on_magic: bool,
}
impl GateWriter {
    pub(super) fn new(inner: Box<dyn Writer>, stop_on_magic: bool) -> (Self, Arc<Gate>) {
        let gate = Arc::new(Gate::default());
        (
            Self {
                inner,
                gate: gate.clone(),
                until: if stop_on_magic { usize::MAX } else { 17 },
                stop_on_magic,
            },
            gate,
        )
    }
}
impl AsyncWrite for GateWriter {
    fn poll_write(
        mut self: Pin<&mut Self>,
        cx: &mut Context<'_>,
        buf: &[u8],
    ) -> Poll<io::Result<usize>> {
        let n = self.gate.accepted.load(SeqCst);
        if self.stop_on_magic && buf == crate::format::MAGIC {
            self.stop_on_magic = false;
            self.until = n + 2;
        }
        let size = if n >= self.until {
            self.gate.waker.register(cx.waker());
            self.gate.entered.notify_one();
            match self.gate.action.load(SeqCst) {
                0 => return Poll::Pending,
                2 => return Poll::Ready(Err(io::Error::other("b4 injected short write"))),
                _ => buf.len(),
            }
        } else {
            buf.len().min(self.until - n)
        };
        let r = Pin::new(&mut self.inner).poll_write(cx, &buf[..size]);
        if let Poll::Ready(Ok(n)) = &r {
            self.gate.accepted.fetch_add(*n, SeqCst);
        }
        r
    }
    fn poll_flush(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<io::Result<()>> {
        Pin::new(&mut self.inner).poll_flush(cx)
    }
    fn poll_shutdown(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<io::Result<()>> {
        Pin::new(&mut self.inner).poll_shutdown(cx)
    }
}
#[async_trait::async_trait]
impl Writer for GateWriter {
    async fn tell(&mut self) -> Result<usize> {
        self.inner.tell().await
    }
    async fn shutdown(&mut self) -> Result<WriteResult> {
        Writer::shutdown(&mut self.inner).await
    }
}
