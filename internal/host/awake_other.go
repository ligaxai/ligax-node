//go:build !linux && !darwin && !windows

package host

import "errors"

func hold(string) (func(), error) { return nil, errors.New("keeping awake is not done on this system") }
