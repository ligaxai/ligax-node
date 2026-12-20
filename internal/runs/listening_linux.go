package runs

import "errors"

// On Linux a pack serves from a container (CheckListening); there is nothing native to check.
func listeners(Ports) ([]listener, error) {
	return nil, errors.New("Linux packs serve from containers, not natively")
}

func parentOf(int) (int, bool) { return 0, false }
