package update

import "errors"

// lstatFacts: Windows has no root and no exec; nothing is launched there.
func lstatFacts(string) (Facts, error) { return Facts{}, errors.New("not on Windows") }
