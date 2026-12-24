package runs

import (
	"context"
	"os"
	"os/exec"
	"path/filepath"
	"regexp"
	"strings"
	"time"

	"github.com/ligaxai/ligax-node/protocol"
)

// SetRelease takes the packs and storage of a release list the machine took (docs/release-list.md). A run
// already going keeps the pack it started with.
func (m *Manager) SetRelease(packs map[string]string, storage protocol.Storage) {
	m.rmu.Lock()
	defer m.rmu.Unlock()
	m.Packs, m.Storage = packs, storage
}

// packs is the packs now, copied under rmu: a self-test reads them over minutes while a list may change them.
func (m *Manager) packs() map[string]string {
	m.rmu.Lock()
	defer m.rmu.Unlock()
	out := make(map[string]string, len(m.Packs))
	for k, v := range m.Packs {
		out[k] = v
	}
	return out
}

func (m *Manager) pack(engine string) string {
	m.rmu.Lock()
	defer m.rmu.Unlock()
	return m.Packs[engine]
}

// takePack reads a run's pack and marks it in use in one step under rmu, so a Prune that runs after any
// SetRelease sees either the pack in use or the new list's, never a gap between the two.
func (m *Manager) takePack(a *active, engine string) string {
	m.rmu.Lock()
	defer m.rmu.Unlock()
	ref := m.Packs[engine]
	a.mu.Lock()
	a.ref = ref
	a.mu.Unlock()
	return ref
}

func (m *Manager) storage() protocol.Storage {
	m.rmu.Lock()
	defer m.rmu.Unlock()
	return m.Storage
}

// CurrentStorage is where order links may point now, for the agent's check of each order.
func (m *Manager) CurrentStorage() protocol.Storage { return m.storage() }

// InUse is the pack the run being carried out runs, if any: Prune keeps it.
func (m *Manager) InUse() []string {
	m.mu.Lock()
	a := m.cur
	m.mu.Unlock()
	if a == nil {
		return nil
	}
	a.mu.Lock()
	defer a.mu.Unlock()
	if a.ref == "" {
		return nil
	}
	return []string{a.ref}
}

// Prune removes the packs this machine holds that keep does not name, and says what it removed. Only what
// a launcher itself put there is touched.
func (m *Manager) Prune(ctx context.Context, keep []string) []string {
	p, ok := m.Launcher.(interface {
		Prune(ctx context.Context, keep map[string]bool) []string
	})
	if !ok {
		return nil
	}
	// What is in use is read under rmu, after the SetRelease that led here: a run that took its pack before
	// is seen, and one that takes it after takes the new list's (takePack).
	m.rmu.Lock()
	// A base fetch or a self-test may be using a pack that is not a run's: nothing is removed while one
	// goes. The next list, or the next start, cleans up.
	m.mu.Lock()
	chore := m.chore + m.fetch
	m.mu.Unlock()
	if chore != "" {
		m.rmu.Unlock()
		return nil
	}
	inUse := append(m.InUse(), m.ServeInUse()...)
	m.rmu.Unlock()
	set := map[string]bool{}
	for _, k := range append(keep, inUse...) {
		set[k] = true
	}
	return p.Prune(ctx, set)
}

var (
	archiveName = regexp.MustCompile(`^[a-z0-9][a-z0-9._-]{0,127}\.(tar\.gz|zip)$`)
	hashName    = regexp.MustCompile(`^[0-9a-f]{64}(\.manifest|\.tmp)?$`)
)

// Prune removes from Dir every archive and unpacked pack that keep does not name (as <archive>@sha256:<hex>).
// Anything else in the folder (a run's pid file, an archive still being downloaded) is left alone.
func (n *Native) Prune(_ context.Context, keep map[string]bool) []string {
	n.mu.Lock()
	defer n.mu.Unlock()
	archives, sums := map[string]bool{}, map[string]bool{}
	for ref := range keep {
		if m := packRef.FindStringSubmatch(ref); m != nil {
			archives[m[1]], sums[m[3]] = true, true
		}
	}
	entries, err := os.ReadDir(n.Dir)
	if err != nil {
		return nil
	}
	var gone []string
	for _, e := range entries {
		name := e.Name()
		switch {
		case archiveName.MatchString(name) && e.Type().IsRegular() && !archives[name]:
			if os.Remove(filepath.Join(n.Dir, name)) == nil {
				gone = append(gone, name)
			}
		case hashName.MatchString(name) && !sums[name[:64]]:
			p := filepath.Join(n.Dir, name)
			if e.IsDir() {
				n.removeTree(p) // also its .manifest
				gone = append(gone, name)
			} else if os.Remove(p) == nil {
				gone = append(gone, name)
			}
		}
	}
	return gone
}

// Prune removes the pack images this machine pulled that keep does not name: every image under LigaX's
// registry path (Registry, built into the program), so an engine the list dropped goes too, and the same under
// the pool registry (PoolRegistry) unless keep holds KeepUnder for it. Nothing outside those paths is touched,
// so the person's own images are never removed. No registry: nothing is removed.
func (d Docker) Prune(ctx context.Context, keep map[string]bool) []string {
	var under []string
	for _, r := range []string{d.Registry, d.PoolRegistry} {
		if r != "" && !keep[KeepUnder(r)] {
			under = append(under, r)
		}
	}
	if len(under) == 0 {
		return nil
	}
	ours := func(repo string) bool {
		for _, r := range under {
			if strings.HasPrefix(repo, r+"/") && !strings.Contains(strings.TrimPrefix(repo, r+"/"), "/") {
				return true
			}
		}
		return false
	}
	c, cancel := context.WithTimeout(ctx, 30*time.Second)
	out, err := exec.CommandContext(c, d.bin(), "image", "ls", "--digests", "--format",
		"{{.Repository}}@{{.Digest}}").Output()
	cancel()
	if err != nil {
		return nil
	}
	var gone []string
	{
		for _, ref := range strings.Fields(string(out)) {
			repo, _, _ := strings.Cut(ref, "@")
			if keep[ref] || CheckImage(ref) != nil || !ours(repo) {
				continue
			}
			c, cancel := context.WithTimeout(ctx, 2*time.Minute)
			// Refused while a container uses it, which is what should happen.
			if exec.CommandContext(c, d.bin(), "image", "rm", ref).Run() == nil {
				gone = append(gone, ref)
			}
			cancel()
		}
	}
	return gone
}

// PackRefs are the packs this program would run now, one per engine: what a self-update keeps on disk until
// the new version has passed its health check, so a machine that goes back still has them
// (docs/release-list.md, "Packs a machine no longer needs").
func (m *Manager) PackRefs() []string {
	var out []string
	for _, ref := range m.packs() {
		out = append(out, ref)
	}
	return out
}

func (m *Manager) updating() bool { return m.Updating != nil && m.Updating() }

// Busy says whether replacing the program now would cut work short: a run, a base download, a self-test, or
// a chat being answered. A self-update is refused `busy` meanwhile, and Wedge sends it again later.
func (m *Manager) Busy() bool {
	m.mu.Lock()
	busy := m.cur != nil || m.chore != "" || m.fetch != ""
	m.mu.Unlock()
	if busy {
		return true
	}
	s := m.sv()
	s.mu.Lock()
	defer s.mu.Unlock()
	return s.inflight() > 0
}
