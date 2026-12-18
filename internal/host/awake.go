package host

import "sync"

// KeepAwake stops the machine from sleeping on its own, for lack of anyone at it, while LigaX work runs on it, and
// release ends that. Only that idle sleep: a lid closed, the sleep button or a person choosing to sleep still sleep the
// machine (R3.4a), and a run then goes on from its checkpoint when it wakes (R1.10). Without it a desktop set to sleep
// after twenty quiet minutes (Ubuntu's default, and Windows') sleeps in the middle of a run: a training run counts
// as no one at the machine.
//
// Holds are counted: the machine stays awake while any is held. A hold that cannot be taken (no inhibitor on this
// machine) is logged by the caller through why it returns, and the work goes on: sleep then only pauses it.
func KeepAwake(why string) (release func(), err error) {
	awake.mu.Lock()
	defer awake.mu.Unlock()
	if awake.held == 0 {
		stop, err := holdFn(why)
		if err != nil {
			return func() {}, err
		}
		awake.stop = stop
	}
	awake.held++
	var once sync.Once
	return func() {
		once.Do(func() {
			awake.mu.Lock()
			defer awake.mu.Unlock()
			awake.held--
			if awake.held == 0 && awake.stop != nil {
				awake.stop()
				awake.stop = nil
			}
		})
	}, nil
}

var holdFn = hold // tests count holds without touching the machine

var awake struct {
	mu   sync.Mutex
	held int
	stop func()
}
