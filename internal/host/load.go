package host

import "runtime"

// Load is the machine's load over the last minute per processor: 1 means every processor kept busy. Nil
// where it cannot be read (Windows has no load average).
func Load() *float64 {
	l, ok := loadavg1()
	if !ok || l < 0 {
		return nil
	}
	return ptr(l / float64(max(runtime.NumCPU(), 1)))
}
