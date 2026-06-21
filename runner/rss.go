package runner

import (
	"runtime"
	"sync/atomic"
	"syscall"
	"time"
)

// sampleRSS starts a background sampler that tracks the process's peak resident
// set size in bytes until the returned stop function is called. It reads
// ru_maxrss, which is the kernel's own high-water mark, so the peak is captured
// even between samples. The pointer holds the peak in bytes. This measures the
// whole process, which is the honest figure for an in-process library; an
// out-of-process server is measured separately by the container bridge. See
// bench spec doc 06.
func sampleRSS(interval time.Duration) (stop func(), peak *int64) {
	peak = new(int64)
	done := make(chan struct{})
	read := func() {
		var ru syscall.Rusage
		if err := syscall.Getrusage(syscall.RUSAGE_SELF, &ru); err != nil {
			return
		}
		b := maxRSSBytes(ru.Maxrss)
		for {
			old := atomic.LoadInt64(peak)
			if b <= old {
				break
			}
			if atomic.CompareAndSwapInt64(peak, old, b) {
				break
			}
		}
	}
	read()
	go func() {
		t := time.NewTicker(interval)
		defer t.Stop()
		for {
			select {
			case <-done:
				read()
				return
			case <-t.C:
				read()
			}
		}
	}()
	return func() { close(done) }, peak
}

// maxRSSBytes converts ru_maxrss to bytes. Linux reports kilobytes; darwin and
// the BSDs report bytes.
func maxRSSBytes(maxrss int64) int64 {
	if runtime.GOOS == "linux" {
		return maxrss * 1024
	}
	return maxrss
}
