package runs

import "runtime"

// inBackground runs f on an OS thread of its own whose scheduling priority is lowered first (M7d, c):
// a self-test base is many GB fetched while the owner works, and its hashing and copying give way to
// them (lowerThread says what each system lowers). It returns once f has. Only the thread is lowered, never the program: a run, the self-test and a model
// server measure and serve at normal priority. The thread is never unlocked, so Go ends it with the
// goroutine and the lowered priority leaves with it (on Linux a thread cannot raise itself back).
// A system that cannot lower it runs f as it is: a slower download is the only thing at stake.
func inBackground(f func()) {
	done := make(chan struct{})
	go func() {
		defer close(done)
		runtime.LockOSThread()
		lowerThread()
		f()
	}()
	<-done
}
