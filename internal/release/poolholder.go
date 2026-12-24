package release

import (
	"context"
	"crypto/ed25519"
	"errors"
	"fmt"
	"io"
	"net/http"
	"strings"
	"sync"
	"time"
)

// ErrNoPool is the release address's 404 for the pool list: this machine is not one of LigaX's own, the pool
// channel is off, or no pool list is published. Wedge answers all three the same way, so a customer's machine
// learns nothing from it. Normal, and quiet.
var ErrNoPool = errors.New("no pool list for this machine")

// Pool fetches the pool list with each release list and keeps the last one taken, in memory only: it is asked
// for again at every start, so nothing of it is left on a machine that stops being a pool box.
type Pool struct {
	Keys    []ed25519.PublicKey // the release keys built into the program
	Address string              // the release address; the files are under PoolDir
	// Token is the machine's Wedge access token: the pool list is asked for as the machine, never anonymously,
	// because Wedge answers it only to machines LigaX owns.
	Token func(ctx context.Context) (string, error)
	// Fetch overrides how a file is read (tests). It returns ErrNoPool for a 404.
	Fetch func(ctx context.Context, name string, max int64) ([]byte, error)
	Now   func() time.Time

	mu    sync.Mutex
	list  *PoolList
	known bool  // a pool list was taken, or the address said there is none: until then, nothing is pruned
	floor int64 // the highest serial taken since start
}

// List is the pool list held, nil with none, and whether the machine knows where it stands yet: false until
// the first fetch was answered, so what was pulled from the pool before a restart is not removed meanwhile.
// A held list past its expiry (with the clock allowance) is no list, but known: its packs drop out and their
// images are pruned. The expiry is the only bound on a list nobody renews, so it holds in a running program
// as it does when a list is taken.
func (p *Pool) List() (*PoolList, bool) {
	p.mu.Lock()
	defer p.mu.Unlock()
	if p.expiredLocked() {
		return nil, true
	}
	return p.list, p.known
}

// expiredLocked says the held list is past its expiry. p.mu is held.
func (p *Pool) expiredLocked() bool {
	return p.list != nil && !p.now().Add(-Skew).Before(p.list.ExpiresAt)
}

// DropExpired lets go of a held list once it is past its expiry, and says it did: the program checks this
// every minute, so a list nobody renews stops giving packs at its expiry, not at the next fetch hours later.
func (p *Pool) DropExpired() bool {
	p.mu.Lock()
	defer p.mu.Unlock()
	if !p.expiredLocked() {
		return false
	}
	p.list = nil
	return true
}

// Refresh fetches the pool list and takes it if it checks out. changed says the packs it gives changed. A
// 404 is no pool list, and no error. Any other failure leaves the machine on what it held, as for the release
// list.
func (p *Pool) Refresh(ctx context.Context) (changed bool, err error) {
	list, err := p.get(ctx, PoolListFile, maxList)
	var sig []byte
	if err == nil {
		sig, err = p.get(ctx, PoolSigFile, maxSig)
	}
	p.mu.Lock()
	defer p.mu.Unlock()
	if errors.Is(err, ErrNoPool) {
		changed = !p.known || p.list != nil
		p.list, p.known = nil, true
		return changed, nil
	}
	if err == nil {
		var l *PoolList
		if l, err = VerifyPool(list, sig, p.Keys, p.now()); err == nil {
			if changed, err = p.takeLocked(l); err == nil {
				return changed, nil
			}
		}
	}
	// Any failure leaves the machine on what it held, unless what it held has expired meanwhile: then it is
	// dropped, and changed tells the caller to take its packs away.
	if p.expiredLocked() {
		p.list, p.known = nil, true
		return true, err
	}
	return false, err
}

// takeLocked takes a checked pool list. p.mu is held.
func (p *Pool) takeLocked(l *PoolList) (changed bool, err error) {
	// A Wedge that serves an older pool list than one already taken is refused: it could otherwise bring back
	// a pack the publisher replaced. Since start only: across a restart the expiry is the bound.
	if l.Serial < p.floor {
		return false, problem("old_serial", "pool list serial %d is below %d", l.Serial, p.floor)
	}
	if p.list != nil && p.list.Serial == l.Serial && p.known {
		return false, nil
	}
	p.list, p.known, p.floor = l, true, l.Serial
	return true, nil
}

func (p *Pool) now() time.Time {
	if p.Now != nil {
		return p.Now()
	}
	return time.Now()
}

func (p *Pool) get(ctx context.Context, name string, limit int64) ([]byte, error) {
	if p.Fetch != nil {
		return p.Fetch(ctx, name, limit)
	}
	token, err := p.Token(ctx)
	if err != nil {
		return nil, err
	}
	return fetchAsMachine(ctx, strings.TrimRight(p.Address, "/")+"/"+PoolDir+"/"+name, token, limit)
}

// fetchAsMachine is fetch with the machine's access token. The token goes in the header only, and no error
// carries it.
func fetchAsMachine(ctx context.Context, url, token string, limit int64) ([]byte, error) {
	if !strings.HasPrefix(url, "https://") {
		return nil, fmt.Errorf("the release address must be https: %s", url)
	}
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, url, nil)
	if err != nil {
		return nil, err
	}
	req.Header.Set("Authorization", "Bearer "+token)
	res, err := httpClient.Do(req)
	if err != nil {
		return nil, err
	}
	defer res.Body.Close()
	if res.StatusCode == http.StatusNotFound {
		return nil, ErrNoPool
	}
	if res.StatusCode != http.StatusOK {
		return nil, fmt.Errorf("%s: %s", url, res.Status)
	}
	b, err := io.ReadAll(io.LimitReader(res.Body, limit+1))
	if err != nil {
		return nil, err
	}
	if int64(len(b)) > limit {
		return nil, fmt.Errorf("%s is larger than %d bytes", url, limit)
	}
	return b, nil
}
