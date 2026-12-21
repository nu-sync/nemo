//! A partial frame or a full socket buffer must not start a new timeout.
//! The worker exclusively owns this stream. Only finalization uses nonblocking I/O.
use super::*;

pub(super) struct FinalIo<'a> {
    pub stream: &'a mut UnixStream,
    pub wake: &'a WakePipe,
    pub canceled: &'a AtomicBool,
    pub shutting_down: &'a AtomicBool,
    pub deadline: Instant,
}

impl FinalIo<'_> {
    fn transfer(
        &mut self,
        events: i16,
        mut op: impl FnMut(&mut UnixStream) -> io::Result<usize>,
    ) -> io::Result<usize> {
        loop {
            if self.canceled.load(Ordering::Acquire) || self.shutting_down.load(Ordering::Acquire) {
                return Err(io::Error::other("finalization canceled"));
            }
            if Instant::now() >= self.deadline {
                return Err(io::ErrorKind::TimedOut.into());
            }
            match op(self.stream) {
                Err(e) if e.kind() == io::ErrorKind::WouldBlock => {}
                result => return result,
            }
            match poll_io_or_cancel(
                self.stream.as_raw_fd(),
                events,
                self.wake,
                self.canceled,
                self.shutting_down,
                self.deadline,
            )
            .map_err(io::Error::other)?
            {
                PollResult::Readable => {}
                PollResult::Canceled => return Err(io::Error::other("finalization canceled")),
                PollResult::TimedOut => return Err(io::ErrorKind::TimedOut.into()),
            }
        }
    }
}

impl Read for FinalIo<'_> {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        self.transfer(libc::POLLIN, |s| s.read(buf))
    }
}

impl Write for FinalIo<'_> {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        self.transfer(libc::POLLOUT, |s| s.write(buf))
    }
    fn write_vectored(&mut self, bufs: &[io::IoSlice<'_>]) -> io::Result<usize> {
        self.transfer(libc::POLLOUT, |s| s.write_vectored(bufs))
    }
    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn partial_header_and_full_send_buffer_share_one_deadline() {
        let (mut stream, mut peer) = UnixStream::pair().unwrap();
        stream.set_nonblocking(true).unwrap();
        peer.write_all(b"NT").unwrap();
        let wake = WakePipe::new().unwrap();
        let flag = AtomicBool::new(false);
        let mut io = FinalIo {
            stream: &mut stream,
            wake: &wake,
            canceled: &flag,
            shutting_down: &flag,
            deadline: Instant::now() + Duration::from_millis(20),
        };
        let result = FrameReader::new().read_frame_ref(&mut io).map(|_| ());
        assert_eq!(final_failure(&result.unwrap_err()), "timeout");
        // A subsequent attempt must not get another budget, even if writable.
        io.deadline = Instant::now();
        assert_eq!(
            io.write(b"audio").unwrap_err().kind(),
            io::ErrorKind::TimedOut
        );
        io.deadline = Instant::now() + Duration::from_millis(20);
        let err = io.write_all(&vec![0; 4 * 1024 * 1024]).unwrap_err();
        assert_eq!(err.kind(), io::ErrorKind::TimedOut);
    }

    #[test]
    fn malformed_or_rejected_results_do_not_look_like_socket_loss() {
        let mut reader = FrameReader::new();
        let bad_header = reader
            .read_frame_ref(&mut &[0u8; 16][..])
            .map(|_| ())
            .unwrap_err();
        assert_eq!(final_failure(&bad_header), "engine_or_protocol");
        assert_eq!(
            final_failure(&anyhow!("nemo-engine error: Broken pipe")),
            "engine_or_protocol"
        );
        assert_eq!(
            final_failure(
                &anyhow::Error::from(io::Error::from(io::ErrorKind::BrokenPipe)).context("send")
            ),
            "disconnect"
        );
    }
}
