//go:build !linux && !darwin && !windows

package service

// Service is installed on Linux only in this version; elsewhere Default says so and the program
// tells the person to start `ligax-node run` themselves.
type Service struct {
	System bool
}

func Default(string) (*Service, error) { return nil, ErrUnsupported }

func (s *Service) Install() error   { return ErrUnsupported }
func (s *Service) Restart() error   { return ErrUnsupported }
func (s *Service) Installed() bool  { return false }
func (s *Service) Note() string     { return "" }
func (s *Service) Uninstall() error { return ErrUnsupported }

func (s *Service) Preflight() error { return ErrUnsupported }
