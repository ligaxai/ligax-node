package host

// OnMains says whether the machine runs on mains power now: nil when it cannot tell (R3.4a: training runs on mains
// only, unless the machine's owner changed that). A machine with no battery runs on mains.
func OnMains() *bool { return onMains("/sys/class/power_supply") }
